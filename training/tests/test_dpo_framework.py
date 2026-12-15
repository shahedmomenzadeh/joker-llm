"""Unit tests for the Gemma 4 E2B DPO data unwrapping, loss math, and trainer helpers."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from training.callbacks import HFStepCheckpointCallback
from training.dpo_config import DPOTrainConfig
from training.dpo_data import (
    DataCollatorForDPO,
    build_dpo_example,
    prepare_dpo_datasets,
    unwrap_sft_conversations,
)
from training.tests.test_training_framework import MockGemma4Tokenizer
from training.train_gemma4_dpo import compute_dpo_loss, compute_sequence_logps


class DualAdapterStub:
    """PEFT-like stub with both 'default' and 'ref' adapters."""

    def __init__(self) -> None:
        self.peft_config = {"default": object(), "ref": object()}
        self.last_selected_adapters: list[str] | None = None

    def save_pretrained(self, path: str, selected_adapters: list[str] | None = None) -> None:
        self.last_selected_adapters = selected_adapters
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "adapter_model.safetensors").write_bytes(b"stub")


class TestDPOFramework(unittest.TestCase):
    def test_dpo_config_validation_and_roundtrip(self) -> None:
        cfg = DPOTrainConfig()
        self.assertEqual(cfg.validate(), [])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dpo_cfg.json"
            cfg.save(p)
            loaded = DPOTrainConfig.load(p)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())

        with self.assertRaises(ValueError):
            DPOTrainConfig(beta=0.0).validate()
        with self.assertRaises(ValueError):
            DPOTrainConfig(label_smoothing=0.5).validate()
        with self.assertRaises(ValueError):
            DPOTrainConfig(dpo_data_dir=None, dpo_dataset_id=None).validate()

    def test_unwrap_sft_conversations_single_and_multiturn(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "prompt1"},
                    {"role": "assistant", "content": "joke1"},
                ],
                "meta": {
                    "tier": "tier1_topic_llm",
                    "joke_keys": ["k1"],
                    "source_files": ["f1.json"],
                    "is_nsfw": False,
                    "style": "one_liner",
                },
            },
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "a2"},
                    {"role": "user", "content": "u3"},
                    {"role": "assistant", "content": "a3"},
                ],
                "meta": {
                    "tier": "tier4_multiturn",
                    "joke_keys": ["k2", "k3", "k4"],
                    "source_files": ["f2.json", "f3.json", "f4.json"],
                    "is_nsfw": True,
                },
            },
        ]

        out = unwrap_sft_conversations(rows, split_name="train")
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0]["id"], "train:0:t0")
        self.assertFalse(out[0]["meta"]["was_unwrapped"])
        self.assertEqual(out[0]["chosen"], "joke1")

        self.assertEqual([r["id"] for r in out[1:]], ["train:1:t0", "train:1:t1", "train:1:t2"])
        self.assertEqual([r["chosen"] for r in out[1:]], ["a1", "a2", "a3"])
        self.assertEqual([r["prompt_messages"][-1]["content"] for r in out[1:]], ["u1", "u2", "u3"])
        self.assertTrue(all(r["meta"]["was_unwrapped"] for r in out[1:]))
        self.assertTrue(all(r["prompt_messages"][0]["role"] == "system" for r in out))
        self.assertEqual(out[2]["meta"]["joke_key"], "k3")

    def test_build_dpo_example_and_collator(self) -> None:
        tok = MockGemma4Tokenizer()
        raw_splits = {
            "train": [
                {
                    "prompt_messages": [
                        {"role": "system", "content": "شوخ‌طبع"},
                        {"role": "user", "content": "یه جوک بگو"},
                    ],
                    "chosen": "این یک جوک خوب است",
                    "rejected": "این بد است",
                },
                {
                    "prompt_messages": [{"role": "user", "content": "کوتاه بگو"}],
                    "chosen": "خنده",
                    "rejected": "تکراری تکراری تکراری",
                },
                {
                    "prompt_messages": [{"role": "user", "content": "یکسان"}],
                    "chosen": "same",
                    "rejected": "same",
                },
            ],
            "validation": [
                {
                    "prompt_messages": [{"role": "user", "content": "بگو"}],
                    "chosen": "خوب",
                    "rejected": "بد",
                }
            ],
        }
        prepared, summary = prepare_dpo_datasets(
            raw_splits, tokenizer=tok, max_seq_length=512, enable_thinking=False
        )
        self.assertEqual(summary["train"]["count"], 2)
        self.assertEqual(summary["train"]["dropped_invalid"], 1)

        ex0 = build_dpo_example(
            raw_splits["train"][0]["prompt_messages"],
            chosen="این یک جوک خوب است",
            rejected="این بد است",
            tokenizer=tok,
            max_seq_length=512,
        )
        chosen_trained = tok.decode([x for x in ex0["chosen_labels"] if x != -100])
        rejected_trained = tok.decode([x for x in ex0["rejected_labels"] if x != -100])
        self.assertIn("این یک جوک خوب است", chosen_trained)
        self.assertNotIn("یه جوک بگو", chosen_trained)
        self.assertIn("این بد است", rejected_trained)

        collator = DataCollatorForDPO(pad_token_id=tok.pad_token_id, pad_to_multiple_of=8)
        batch = collator([prepared["train"][0], prepared["train"][1]])
        self.assertEqual(batch["chosen_input_ids"].shape[1] % 8, 0)
        self.assertEqual(batch["rejected_input_ids"].shape[1] % 8, 0)
        pad_mask = batch["chosen_attention_mask"] == 0
        if pad_mask.any():
            self.assertTrue((batch["chosen_labels"][pad_mask] == -100).all().item())

    def test_sequence_logps_and_dpo_loss(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 6, 10, requires_grad=True)
        labels = torch.tensor(
            [
                [-100, -100, 3, 5, 1, -100],
                [-100, 2, 4, 6, 7, 1],
            ],
            dtype=torch.long,
        )
        sum_logps, mean_logps = compute_sequence_logps(logits, labels)

        # Cross-check against explicit log_softmax indexing on row 0 (positions 2,3,4 predicted by 1,2,3)
        ls = F.log_softmax(logits[0, :-1].float(), dim=-1)
        expected_sum0 = ls[1, 3] + ls[2, 5] + ls[3, 1]
        self.assertAlmostEqual(float(sum_logps[0].item()), float(expected_sum0.item()), places=5)
        self.assertAlmostEqual(float(mean_logps[0].item()), float(expected_sum0.item() / 3.0), places=5)

        pol_chosen = torch.tensor([-2.0, -1.5], requires_grad=True)
        pol_rejected = torch.tensor([-4.0, -3.5], requires_grad=True)
        ref_chosen = torch.tensor([-3.0, -2.5])
        ref_rejected = torch.tensor([-3.0, -2.5])

        loss, metrics = compute_dpo_loss(
            pol_chosen,
            pol_rejected,
            ref_chosen,
            ref_rejected,
            beta=0.1,
            label_smoothing=0.0,
            policy_chosen_mean_logps=torch.tensor([-0.5, -0.4], requires_grad=True),
            rpo_alpha=0.1,
        )
        loss.backward()
        self.assertIsNotNone(pol_chosen.grad)
        self.assertIsNotNone(pol_rejected.grad)
        self.assertGreater(float(metrics["rewards/margins"].item()), 0.0)
        self.assertEqual(float(metrics["rewards/accuracies"].item()), 1.0)

        # Higher chosen preference should strictly decrease pure DPO loss
        loss_low, _ = compute_dpo_loss(
            torch.tensor([-5.0]), torch.tensor([-2.0]), torch.tensor([-3.0]), torch.tensor([-3.0]), beta=0.1
        )
        loss_high, _ = compute_dpo_loss(
            torch.tensor([-1.0]), torch.tensor([-5.0]), torch.tensor([-3.0]), torch.tensor([-3.0]), beta=0.1
        )
        self.assertLess(float(loss_high.item()), float(loss_low.item()))
        self.assertTrue(math.isfinite(float(loss_high.item())))

    def test_hf_callback_stages_only_default_adapter_for_dual_peft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cb = HFStepCheckpointCallback(
                hub_model_id="shahedm2001/gemma4-e2b-joker-dpo-lora",
                hf_checkpoint_steps=50,
                output_dir=tmp,
                tokenizer=MockGemma4Tokenizer(),
                config_dict={"beta": 0.1},
                token="hf_test",
            )
            stub = DualAdapterStub()
            cb._stage_adapter(stub, step=50, tag="step-50")
            self.assertEqual(stub.last_selected_adapters, ["default"])


if __name__ == "__main__":
    unittest.main()
