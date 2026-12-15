"""Dataset loading, exact assistant-only loss masking, collation, and startup audit."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
    add_generation_prompt: bool = False,
) -> list[int]:
    """Render messages via chat template and return token IDs across transformers/processor APIs."""
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = enable_thinking
        if "return_dict" in sig.parameters:
            kwargs["return_dict"] = False
    except (TypeError, ValueError):
        pass

    result = tokenizer.apply_chat_template(messages, **kwargs)
    # Handle BatchEncoding / dict / nested [[...]] returns from Processor or Tokenizer.
    if isinstance(result, dict) or hasattr(result, "input_ids"):
        ids = result["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            return list(ids[0])
        return list(ids)
    if isinstance(result, torch.Tensor):
        result = result.tolist()
    if result and isinstance(result[0], list):
        return list(result[0])
    return list(result)


def build_masked_example(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Tokenize a multi-turn conversation and mask non-assistant tokens with -100.

    Uses incremental-prefix chat-template tokenization so every assistant turn
    (including its closing turn/EOS token) is unmasked without fragile string matching.
    """
    if not messages:
        raise ValueError("Conversation messages list cannot be empty.")

    full_ids = _apply_chat_template_ids(
        tokenizer, messages, enable_thinking=enable_thinking, add_generation_prompt=False
    )
    labels = [-100] * len(full_ids)

    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        # Tokenize prefix strictly before assistant content (with generation prompt open so
        # only the assistant body + closing turn token are trained, not the "<|turn>model\n" header).
        if idx > 0:
            prefix_with_header = _apply_chat_template_ids(
                tokenizer,
                messages[:idx],
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
            )
            start = len(prefix_with_header)
        else:
            start = 0

        prefix_after = _apply_chat_template_ids(
            tokenizer,
            messages[: idx + 1],
            enable_thinking=enable_thinking,
            add_generation_prompt=False,
        )
        end = min(len(prefix_after), len(full_ids))

        # Safety check: verify prefix alignment; if tokenizer merged boundary tokens differently,
        # step start back until within bounds.
        if start > end:
            prefix_before = _apply_chat_template_ids(
                tokenizer,
                messages[:idx],
                enable_thinking=enable_thinking,
                add_generation_prompt=False,
            )
            start = min(len(prefix_before), end)

        for pos in range(start, end):
            labels[pos] = full_ids[pos]

    was_truncated = len(full_ids) > max_seq_length
    if was_truncated:
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    attention_mask = [1] * len(full_ids)
    trained_tokens = sum(1 for lbl in labels if lbl != -100)

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "length": len(full_ids),
        "trained_tokens": trained_tokens,
        "was_truncated": was_truncated,
    }


class PreparedSFTDataset(Dataset):
    """In-memory tokenized SFT dataset exposing ``length`` for ``group_by_length``."""

    def __init__(self, examples: list[dict[str, Any]]) -> None:
        self.examples = examples
        self.lengths = [ex["length"] for ex in examples]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        ex = self.examples[idx]
        return {
            "input_ids": ex["input_ids"],
            "attention_mask": ex["attention_mask"],
            "labels": ex["labels"],
        }


class DataCollatorForAssistantOnlySFT:
    """Right-pad variable-length input_ids, attention_mask, and labels (-100)."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_input_ids: list[list[int]] = []
        batch_attention: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def load_sft_splits(
    dataset_id: str | None = None,
    local_data_dir: str | Path | None = None,
    token: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load train/validation/test conversation lists from local JSONL or Hugging Face Hub."""
    splits: dict[str, list[dict[str, Any]]] = {}
    if local_data_dir is not None:
        base = Path(local_data_dir)
        for split in ("train", "validation", "test"):
            path = base / f"{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Expected split file missing: {path}")
            with path.open("r", encoding="utf-8") as f:
                splits[split] = [json.loads(line) for line in f if line.strip()]
        return splits

    if not dataset_id:
        raise ValueError("Either dataset_id or local_data_dir must be provided.")

    from datasets import load_dataset  # Lazy import

    ds = load_dataset(dataset_id, token=token)
    for split in ("train", "validation", "test"):
        if split not in ds:
            raise KeyError(f"Split '{split}' not found in dataset '{dataset_id}'.")
        splits[split] = [dict(row) for row in ds[split]]
    return splits


def prepare_sft_datasets(
    raw_splits: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> tuple[dict[str, PreparedSFTDataset], dict[str, Any]]:
    """Tokenize and mask all splits, dropping any pathological zero-label rows."""
    datasets_out: dict[str, PreparedSFTDataset] = {}
    summary: dict[str, Any] = {}

    for split_name, rows in raw_splits.items():
        examples: list[dict[str, Any]] = []
        dropped_no_target = 0
        truncated_count = 0
        total_tokens = 0
        total_trained = 0

        for row in rows:
            ex = build_masked_example(
                row["messages"],
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                enable_thinking=enable_thinking,
            )
            if ex["trained_tokens"] == 0:
                dropped_no_target += 1
                continue
            if ex["was_truncated"]:
                truncated_count += 1
            total_tokens += ex["length"]
            total_trained += ex["trained_tokens"]
            examples.append(ex)

        datasets_out[split_name] = PreparedSFTDataset(examples)
        lengths = sorted(ex["length"] for ex in examples)
        n = len(lengths)
        summary[split_name] = {
            "count": n,
            "dropped_no_target": dropped_no_target,
            "truncated": truncated_count,
            "max_len": lengths[-1] if lengths else 0,
            "p95_len": lengths[int(0.95 * n)] if lengths else 0,
            "median_len": lengths[n // 2] if lengths else 0,
            "trained_token_ratio": round(total_trained / max(total_tokens, 1), 4),
        }

    return datasets_out, summary


def audit_token_masking(
    dataset: PreparedSFTDataset,
    tokenizer: Any,
    num_samples: int = 2,
    min_ratio: float = 0.05,
    max_ratio: float = 0.95,
) -> dict[str, Any]:
    """Verify assistant-only masking sanity and print decoded masked/unmasked spans."""
    if len(dataset) == 0:
        raise RuntimeError("Prepared dataset is empty after masking!")

    total_tokens = sum(ex["length"] for ex in dataset.examples)
    total_trained = sum(ex["trained_tokens"] for ex in dataset.examples)
    ratio = total_trained / max(total_tokens, 1)

    if ratio < min_ratio or ratio > max_ratio:
        raise RuntimeError(
            f"Suspicious trained token ratio {ratio:.3f} (expected within [{min_ratio}, {max_ratio}]). "
            "Check chat template masking alignment."
        )

    previews: list[dict[str, Any]] = []
    for idx in range(min(num_samples, len(dataset))):
        ex = dataset.examples[idx]
        masked_ids = [tid for tid, lbl in zip(ex["input_ids"], ex["labels"]) if lbl == -100]
        trained_ids = [lbl for lbl in ex["labels"] if lbl != -100]
        previews.append(
            {
                "index": idx,
                "total_tokens": ex["length"],
                "trained_tokens": ex["trained_tokens"],
                "masked_preview": tokenizer.decode(masked_ids[:80], skip_special_tokens=False),
                "trained_preview": tokenizer.decode(trained_ids[:120], skip_special_tokens=False),
            }
        )

    return {"trained_token_ratio": round(ratio, 4), "previews": previews}
