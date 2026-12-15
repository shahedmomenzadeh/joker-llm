"""Unit and integration tests for the Gemma 4 E2B LoRA training framework."""

from __future__ import annotations

import json
import math
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from training.callbacks import HFStepCheckpointCallback, MetricsLoggerCallback, safe_perplexity
from training.config import TrainConfig
from training.data import (
    DataCollatorForAssistantOnlySFT,
    PreparedSFTDataset,
    audit_token_masking,
    build_masked_example,
    load_sft_splits,
    prepare_sft_datasets,
)
from training.train_gemma4_lora import find_unsafe_trainable_params, verify_lora_multimodal_safety


class MockGemma4Tokenizer:
    """Faithful UTF-8 character/special-token mock implementing Gemma 4's turn template."""

    def __init__(self) -> None:
        self.special_tokens = {
            "<pad>": 0,
            "<bos>": 2,
            "<eos>": 1,
            "<|turn>": 100,
            "<turn|>": 101,
            "<|channel>thought\n<channel|>": 102,
        }
        self.id_to_special = {v: k for k, v in self.special_tokens.items()}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._next_id = 200
        self._tok_to_id: dict[str, int] = dict(self.special_tokens)
        self._id_to_tok: dict[int, str] = dict(self.id_to_special)

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        # Split on whitespace while keeping whitespace tokens so decode round-trips cleanly.
        for ch in text:
            if ch not in self._tok_to_id:
                tid = self._next_id
                self._next_id += 1
                self._tok_to_id[ch] = tid
                self._id_to_tok[tid] = ch
            ids.append(self._tok_to_id[ch])
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        return_dict: bool = False,
    ) -> list[int] | str:
        parts: list[str] = ["<bos>"]
        ids: list[int] = [self.bos_token_id]

        # Gemma 4 folds system prompt into the first user turn
        sys_prefix = ""
        start_idx = 0
        if messages and messages[0]["role"] == "system":
            sys_prefix = messages[0]["content"] + "\n\n"
            start_idx = 1

        for idx in range(start_idx, len(messages)):
            msg = messages[idx]
            role = "model" if msg["role"] == "assistant" else msg["role"]
            content = msg["content"]
            if idx == start_idx and role == "user" and sys_prefix:
                content = sys_prefix + content

            header = f"{role}\n"
            parts.extend(["<|turn>", header, content, "<turn|>", "\n"])
            ids.append(self.special_tokens["<|turn>"])
            ids.extend(self._encode_plain(header))
            ids.extend(self._encode_plain(content))
            ids.append(self.special_tokens["<turn|>"])
            ids.extend(self._encode_plain("\n"))

        if add_generation_prompt:
            parts.extend(["<|turn>", "model\n"])
            ids.append(self.special_tokens["<|turn>"])
            ids.extend(self._encode_plain("model\n"))
            if enable_thinking:
                parts.append("<|channel>thought\n<channel|>")
                ids.append(self.special_tokens["<|channel>thought\n<channel|>"])

        return ids if tokenize else "".join(parts)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in self.id_to_special:
                continue
            out.append(self._id_to_tok.get(int(tid), ""))
        return "".join(out)

    def save_pretrained(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text('{"mock": true}', encoding="utf-8")


class DummyAdapterModel:
    """Minimal PEFT-like model stub for testing HFStepCheckpointCallback."""

    def save_pretrained(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "adapter_model.safetensors").write_bytes(b"stub")
        (p / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")


class MockHfApi:
    """Mock HfApi recording repo creations and uploads, with optional transient failure."""

    def __init__(self, fail_first_upload: bool = False) -> None:
        self.fail_first_upload = fail_first_upload
        self.upload_attempts = 0
        self.repos_created: list[dict[str, object]] = []
        self.uploads: list[dict[str, object]] = []

    def create_repo(self, **kwargs: object) -> None:
        self.repos_created.append(kwargs)

    def upload_folder(self, **kwargs: object) -> None:
        self.upload_attempts += 1
        if self.fail_first_upload and self.upload_attempts == 1:
            raise ConnectionError("Simulated transient HF Hub outage")
        folder = Path(str(kwargs["folder_path"]))
        files = sorted(p.name for p in folder.iterdir() if p.is_file())
        self.uploads.append(
            {
                "repo_id": kwargs["repo_id"],
                "path_in_repo": kwargs.get("path_in_repo"),
                "commit_message": kwargs.get("commit_message"),
                "files": files,
            }
        )


class TestTrainingFramework(unittest.TestCase):
    def test_config_validation_and_roundtrip(self) -> None:
        cfg = TrainConfig()
        warnings = cfg.validate()
        self.assertEqual(warnings, [])

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg.save(cfg_path)
            loaded = TrainConfig.load(cfg_path)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())

        bad_cfg = TrainConfig(push_to_hub=True, hub_model_id="invalid_no_slash")
        with self.assertRaises(ValueError):
            bad_cfg.validate()

        misaligned = TrainConfig(hf_checkpoint_steps=75, save_steps=50, eval_steps=50)
        self.assertEqual(len(misaligned.validate()), 2)

    def test_assistant_only_masking_on_real_single_and_multiturn_data(self) -> None:
        sft_dir = Path("sft_output/data")
        if not (sft_dir / "train.jsonl").exists():
            self.skipTest("sft_output/data/train.jsonl not present locally")

        splits = load_sft_splits(local_data_dir=sft_dir)
        train_rows = splits["train"]
        single_row = next(r for r in train_rows if r["meta"]["tier"] == "tier1_topic_llm")
        multi_row = next(r for r in train_rows if r["meta"]["tier"] == "tier4_multiturn")

        tok = MockGemma4Tokenizer()
        for row in (single_row, multi_row):
            ex = build_masked_example(
                row["messages"], tokenizer=tok, max_seq_length=4096, enable_thinking=False
            )
            self.assertEqual(len(ex["input_ids"]), len(ex["labels"]))
            self.assertEqual(len(ex["input_ids"]), len(ex["attention_mask"]))
            self.assertFalse(ex["was_truncated"])

            # Verify every assistant message text + closing <turn|> is in the unmasked tokens,
            # and no user/system prompt text is unmasked.
            trained_ids = [lbl for lbl in ex["labels"] if lbl != -100]
            decoded_trained = tok.decode(trained_ids, skip_special_tokens=False)
            for msg in row["messages"]:
                if msg["role"] == "assistant":
                    self.assertIn(msg["content"], decoded_trained)
                else:
                    self.assertNotIn(msg["content"], decoded_trained)
            self.assertIn("<turn|>", decoded_trained)

        # Test prepare_sft_datasets + audit + collator padding to multiple of 8
        sample_splits = {"train": train_rows[:60], "validation": splits["validation"][:20], "test": splits["test"][:20]}
        prepared, summary = prepare_sft_datasets(
            sample_splits, tokenizer=tok, max_seq_length=4096, enable_thinking=False
        )
        self.assertEqual(summary["train"]["count"], 60)
        audit = audit_token_masking(prepared["train"], tokenizer=tok, num_samples=2)
        self.assertGreater(audit["trained_token_ratio"], 0.15)
        self.assertLess(audit["trained_token_ratio"], 0.90)

        collator = DataCollatorForAssistantOnlySFT(pad_token_id=tok.pad_token_id, pad_to_multiple_of=8)
        batch = collator([prepared["train"][0], prepared["train"][1], prepared["train"][2]])
        self.assertEqual(batch["input_ids"].shape[0], 3)
        self.assertEqual(batch["input_ids"].shape[1] % 8, 0)
        # Padding positions must have attention_mask==0 and labels==-100
        pad_mask = batch["attention_mask"] == 0
        if pad_mask.any():
            self.assertTrue((batch["labels"][pad_mask] == -100).all().item())
            self.assertTrue((batch["input_ids"][pad_mask] == tok.pad_token_id).all().item())

    def test_metrics_logger_and_hf_step_checkpoint_callback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            metrics_cb = MetricsLoggerCallback(output_dir=out_dir)
            tok = MockGemma4Tokenizer()
            model = DummyAdapterModel()
            mock_api = MockHfApi(fail_first_upload=True)

            hf_cb = HFStepCheckpointCallback(
                hub_model_id="shahedm2001/gemma4-e2b-joker-lora",
                hf_checkpoint_steps=50,
                output_dir=out_dir,
                tokenizer=tok,
                config_dict=TrainConfig().to_dict(),
                metrics_callback=metrics_cb,
                token="hf_test",
                max_retries=3,
                hf_api=mock_api,
            )

            args = types.SimpleNamespace()
            # Step 25: should NOT trigger HF upload
            state25 = types.SimpleNamespace(global_step=25, epoch=0.17, is_world_process_zero=True)
            metrics_cb.on_log(args, state25, None, logs={"loss": 2.5, "learning_rate": 1e-4})
            hf_cb.on_save(args, state25, None, model=model)
            self.assertEqual(hf_cb.uploaded_steps, [])

            # Step 50: eval_loss=1.80 -> upload checkpoints/step-50 AND promote best to root (retry recovers from attempt 1)
            state50 = types.SimpleNamespace(global_step=50, epoch=0.34, is_world_process_zero=True)
            metrics_cb.on_log(args, state50, None, logs={"eval_loss": 1.80})
            hf_cb.on_evaluate(args, state50, None, metrics={"eval_loss": 1.80}, model=model)
            hf_cb.on_save(args, state50, None, model=model)
            self.assertEqual(hf_cb.uploaded_steps, [50])
            self.assertEqual(hf_cb.best_step, 50)
            self.assertEqual(mock_api.upload_attempts, 3)  # 1 failed + 1 retry step-50 + 1 root promote

            # Step 100: worse eval_loss=1.95 -> upload checkpoints/step-100, do NOT promote root
            state100 = types.SimpleNamespace(global_step=100, epoch=0.68, is_world_process_zero=True)
            hf_cb.on_evaluate(args, state100, None, metrics={"eval_loss": 1.95}, model=model)
            hf_cb.on_save(args, state100, None, model=model)
            self.assertEqual(hf_cb.uploaded_steps, [50, 100])
            self.assertEqual(hf_cb.best_step, 50)

            paths = [u["path_in_repo"] for u in mock_api.uploads]
            self.assertEqual(paths, ["checkpoints/step-50", None, "checkpoints/step-100"])
            self.assertIn("README.md", mock_api.uploads[1]["files"])

            # Verify metrics_history.jsonl logged train_ppl and eval_ppl accurately
            with (out_dir / "metrics_history.jsonl").open(encoding="utf-8") as mf:
                logged = [json.loads(l) for l in mf]
            self.assertEqual(len(logged), 2)
            self.assertAlmostEqual(logged[0]["train_ppl"], round(math.exp(2.5), 4), places=3)
            self.assertAlmostEqual(logged[1]["eval_ppl"], safe_perplexity(1.80), places=3)

    def test_multimodal_lora_safety_check(self) -> None:
        class Gemma4ClippableLinear(nn.Linear):
            pass

        class DummyGemma4(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_tower = nn.Module()
                self.vision_tower.q_proj = Gemma4ClippableLinear(4, 4)
                self.audio_tower = nn.Module()
                self.audio_tower.v_proj = nn.Linear(4, 4)
                self.language_model = nn.Module()
                self.language_model.q_proj = nn.Linear(4, 4)

        m = DummyGemma4()
        for p in m.parameters():
            p.requires_grad = False
        # Safe: only language_model.q_proj trainable
        m.language_model.q_proj.weight.requires_grad = True
        verify_lora_multimodal_safety(m)
        self.assertEqual(
            find_unsafe_trainable_params(list(m.named_parameters()), list(m.named_modules())),
            [],
        )

        # Unsafe: vision_tower / Gemma4ClippableLinear trainable
        m.vision_tower.q_proj.weight.requires_grad = True
        with self.assertRaises(RuntimeError):
            verify_lora_multimodal_safety(m)


if __name__ == "__main__":
    unittest.main()
