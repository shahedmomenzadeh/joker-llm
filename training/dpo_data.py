"""Preference dataset unwrapping, tokenization, assistant-only masking, and DPO collation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from training.data import build_masked_example


def unwrap_sft_conversations(
    rows: list[dict[str, Any]],
    split_name: str = "train",
) -> list[dict[str, Any]]:
    """Unwrap single- and multi-turn SFT conversations into standalone (prompt, chosen) records.

    For multi-turn rows (e.g. ``tier4_multiturn``), each ``(user, assistant)`` turn pair
    becomes an independent single-turn prompt with the optional leading system message
    preserved and the corresponding assistant turn as ``chosen``.
    """
    unwrapped: list[dict[str, Any]] = []

    for row_idx, row in enumerate(rows):
        messages = row.get("messages") or []
        if not messages:
            continue

        meta = dict(row.get("meta") or {})
        tier = meta.get("tier", "unknown")
        joke_keys = list(meta.get("joke_keys") or [])
        source_files = list(meta.get("source_files") or [])

        system_msg: dict[str, str] | None = None
        start_idx = 0
        if messages[0].get("role") == "system":
            sys_content = (messages[0].get("content") or "").strip()
            if sys_content:
                system_msg = {"role": "system", "content": sys_content}
            start_idx = 1

        total_assistant_turns = sum(
            1 for m in messages[start_idx:] if m.get("role") == "assistant"
        )
        was_unwrapped = total_assistant_turns > 1 or tier == "tier4_multiturn"

        pending_user: str | None = None
        turn_idx = 0
        for msg in messages[start_idx:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role == "user":
                pending_user = content
            elif role == "assistant":
                if pending_user and content:
                    prompt_messages: list[dict[str, str]] = []
                    if system_msg is not None:
                        prompt_messages.append(dict(system_msg))
                    prompt_messages.append({"role": "user", "content": pending_user})

                    joke_key = (
                        joke_keys[turn_idx]
                        if turn_idx < len(joke_keys)
                        else (joke_keys[0] if len(joke_keys) == 1 else None)
                    )
                    source_file = (
                        source_files[turn_idx]
                        if turn_idx < len(source_files)
                        else (source_files[0] if len(source_files) == 1 else None)
                    )
                    unwrapped.append(
                        {
                            "id": f"{split_name}:{row_idx}:t{turn_idx}",
                            "prompt_messages": prompt_messages,
                            "chosen": content,
                            "meta": {
                                "tier": tier,
                                "joke_key": joke_key,
                                "source_file": source_file,
                                "is_nsfw": meta.get("is_nsfw"),
                                "style": meta.get("style"),
                                "turn_index": turn_idx,
                                "was_unwrapped": was_unwrapped,
                            },
                        }
                    )
                pending_user = None
                turn_idx += 1

    return unwrapped


def build_dpo_example(
    prompt_messages: list[dict[str, str]],
    chosen: str,
    rejected: str,
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Tokenize and assistant-mask a (prompt_messages, chosen, rejected) preference pair."""
    chosen_ex = build_masked_example(
        messages=[*prompt_messages, {"role": "assistant", "content": chosen}],
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        enable_thinking=enable_thinking,
    )
    rejected_ex = build_masked_example(
        messages=[*prompt_messages, {"role": "assistant", "content": rejected}],
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        enable_thinking=enable_thinking,
    )

    return {
        "chosen_input_ids": chosen_ex["input_ids"],
        "chosen_attention_mask": chosen_ex["attention_mask"],
        "chosen_labels": chosen_ex["labels"],
        "rejected_input_ids": rejected_ex["input_ids"],
        "rejected_attention_mask": rejected_ex["attention_mask"],
        "rejected_labels": rejected_ex["labels"],
        "chosen_trained_tokens": chosen_ex["trained_tokens"],
        "rejected_trained_tokens": rejected_ex["trained_tokens"],
        "length": max(chosen_ex["length"], rejected_ex["length"]),
        "was_truncated": chosen_ex["was_truncated"] or rejected_ex["was_truncated"],
    }


class PreparedDPODataset(Dataset):
    """In-memory tokenized DPO preference dataset."""

    def __init__(self, examples: list[dict[str, Any]]) -> None:
        self.examples = examples
        self.lengths = [ex["length"] for ex in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        ex = self.examples[idx]
        return {
            "chosen_input_ids": ex["chosen_input_ids"],
            "chosen_attention_mask": ex["chosen_attention_mask"],
            "chosen_labels": ex["chosen_labels"],
            "rejected_input_ids": ex["rejected_input_ids"],
            "rejected_attention_mask": ex["rejected_attention_mask"],
            "rejected_labels": ex["rejected_labels"],
        }


class DataCollatorForDPO:
    """Right-pad chosen and rejected sequences independently to a multiple of ``pad_to_multiple_of``."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def _pad_side(
        self,
        features: list[dict[str, list[int]]],
        prefix: str,
    ) -> dict[str, torch.Tensor]:
        ids_key = f"{prefix}_input_ids"
        mask_key = f"{prefix}_attention_mask"
        lbl_key = f"{prefix}_labels"

        max_len = max(len(f[ids_key]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f[ids_key])
            batch_ids.append(f[ids_key] + [self.pad_token_id] * pad_len)
            batch_mask.append(f[mask_key] + [0] * pad_len)
            batch_labels.append(f[lbl_key] + [-100] * pad_len)

        return {
            ids_key: torch.tensor(batch_ids, dtype=torch.long),
            mask_key: torch.tensor(batch_mask, dtype=torch.long),
            lbl_key: torch.tensor(batch_labels, dtype=torch.long),
        }

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        batch = self._pad_side(features, "chosen")
        batch.update(self._pad_side(features, "rejected"))
        return batch


def load_dpo_splits(
    dpo_data_dir: str | Path | None = None,
    dpo_dataset_id: str | None = None,
    token: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load DPO preference splits (train, validation, optional test) from JSONL or HF Hub."""
    splits: dict[str, list[dict[str, Any]]] = {}
    if dpo_data_dir is not None:
        base = Path(dpo_data_dir)
        for split in ("train", "validation"):
            path = base / f"{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Expected DPO split file missing: {path}")
            with path.open("r", encoding="utf-8") as f:
                splits[split] = [json.loads(line) for line in f if line.strip()]
        test_path = base / "test.jsonl"
        if test_path.exists():
            with test_path.open("r", encoding="utf-8") as f:
                splits["test"] = [json.loads(line) for line in f if line.strip()]
        return splits

    if not dpo_dataset_id:
        raise ValueError("Either dpo_data_dir or dpo_dataset_id must be provided.")

    from datasets import load_dataset  # Lazy import

    ds = load_dataset(dpo_dataset_id, token=token)
    for split in ("train", "validation"):
        if split not in ds:
            raise KeyError(f"Split '{split}' not found in DPO dataset '{dpo_dataset_id}'.")
        splits[split] = [dict(row) for row in ds[split]]
    if "test" in ds:
        splits["test"] = [dict(row) for row in ds["test"]]
    return splits


def prepare_dpo_datasets(
    raw_splits: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> tuple[dict[str, PreparedDPODataset], dict[str, Any]]:
    """Tokenize and mask all DPO preference splits, dropping invalid or zero-target pairs."""
    datasets_out: dict[str, PreparedDPODataset] = {}
    summary: dict[str, Any] = {}

    for split_name, rows in raw_splits.items():
        examples: list[dict[str, Any]] = []
        dropped_invalid = 0
        truncated_count = 0
        total_chosen_trained = 0
        total_rejected_trained = 0

        for row in rows:
            prompt_messages = row.get("prompt_messages") or []
            chosen = (row.get("chosen") or "").strip()
            rejected = (row.get("rejected") or "").strip()
            if not prompt_messages or not chosen or not rejected or chosen == rejected:
                dropped_invalid += 1
                continue

            ex = build_dpo_example(
                prompt_messages=prompt_messages,
                chosen=chosen,
                rejected=rejected,
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                enable_thinking=enable_thinking,
            )
            if ex["chosen_trained_tokens"] == 0 or ex["rejected_trained_tokens"] == 0:
                dropped_invalid += 1
                continue
            if ex["was_truncated"]:
                truncated_count += 1
            total_chosen_trained += ex["chosen_trained_tokens"]
            total_rejected_trained += ex["rejected_trained_tokens"]
            examples.append(ex)

        datasets_out[split_name] = PreparedDPODataset(examples)
        lengths = sorted(ex["length"] for ex in examples)
        n = len(lengths)
        summary[split_name] = {
            "count": n,
            "dropped_invalid": dropped_invalid,
            "truncated": truncated_count,
            "max_len": lengths[-1] if lengths else 0,
            "p95_len": lengths[int(0.95 * n)] if lengths else 0,
            "median_len": lengths[n // 2] if lengths else 0,
            "avg_chosen_tokens": round(total_chosen_trained / max(n, 1), 2),
            "avg_rejected_tokens": round(total_rejected_trained / max(n, 1), 2),
        }

    return datasets_out, summary
