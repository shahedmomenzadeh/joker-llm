#!/usr/bin/env python3
"""Generate SFT-negative / ground-truth-positive preference pairs for DPO training."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

try:
    from training.data import _apply_chat_template_ids, load_sft_splits
    from training.dpo_data import unwrap_sft_conversations
    from training.evaluate_and_merge import load_base_and_adapter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from training.data import _apply_chat_template_ids, load_sft_splits
    from training.dpo_data import unwrap_sft_conversations
    from training.evaluate_and_merge import load_base_and_adapter


def _left_pad_batch(
    token_lists: list[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a batch of prompt token lists for causal generation."""
    max_len = max(len(ids) for ids in token_lists)
    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for ids in token_lists:
        pad_len = max_len - len(ids)
        padded_ids.append([pad_token_id] * pad_len + ids)
        attn_masks.append([0] * pad_len + [1] * len(ids))
    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
    )


def _load_cache(cache_path: Path) -> dict[str, str]:
    """Read previously generated rejected responses keyed by example id."""
    cached: dict[str, str] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec and "rejected" in rec:
                    cached[rec["id"]] = rec["rejected"]
            except json.JSONDecodeError:
                continue
    return cached


def generate_rejected_responses(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    cache_path: Path,
    batch_size: int = 64,
    max_new_tokens: int = 180,
    temperature: float = 0.8,
    top_p: float = 0.9,
    enable_thinking: bool = False,
) -> dict[str, str]:
    """Batch-generate SFT responses for uncached records and stream them to cache_path."""
    cached = _load_cache(cache_path)
    pending = [rec for rec in records if rec["id"] not in cached]
    if not pending:
        print(f"All {len(records)} records already cached in {cache_path}")
        return cached

    print(
        f"Generating {len(pending)}/{len(records)} SFT negatives "
        f"(cached={len(cached)}, batch_size={batch_size})..."
    )

    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
        model.base_model.config.use_cache = True

    device = next(model.parameters()).device
    pad_token_id = (
        getattr(tokenizer, "pad_token_id", None)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", 0)
    )

    # Sort pending items by prompt length to minimize left-padding overhead.
    encoded_pending: list[tuple[dict[str, Any], list[int]]] = []
    for rec in pending:
        prompt_ids = _apply_chat_template_ids(
            tokenizer,
            rec["prompt_messages"],
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
        )
        encoded_pending.append((rec, prompt_ids))
    encoded_pending.sort(key=lambda pair: len(pair[1]))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0

    with cache_path.open("a", encoding="utf-8") as cf:
        for start in range(0, len(encoded_pending), batch_size):
            chunk = encoded_pending[start : start + batch_size]
            batch_recs = [pair[0] for pair in chunk]
            batch_prompt_ids = [pair[1] for pair in chunk]

            input_ids, attention_mask = _left_pad_batch(
                batch_prompt_ids, pad_token_id=pad_token_id, device=device
            )
            prompt_width = input_ids.shape[1]

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0,
                "pad_token_id": pad_token_id,
            }
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            with torch.inference_mode():
                out_ids = model.generate(**gen_kwargs)

            for row_i, rec in enumerate(batch_recs):
                new_toks = out_ids[row_i, prompt_width:]
                reply = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
                cached[rec["id"]] = reply
                cf.write(
                    json.dumps({"id": rec["id"], "rejected": reply}, ensure_ascii=False)
                    + "\n"
                )
            cf.flush()

            done += len(chunk)
            elapsed = max(time.time() - t0, 1e-6)
            rate = done / elapsed
            eta = (len(encoded_pending) - done) / max(rate, 1e-6)
            print(
                f"  Generated {done}/{len(encoded_pending)} ({rate:.1f} ex/s, ETA {eta:.0f}s)"
            )

    return cached


def write_dpo_split(
    records: list[dict[str, Any]],
    rejected_by_id: dict[str, str],
    output_path: Path,
) -> dict[str, Any]:
    """Filter degenerate pairs and write final DPO JSONL split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped_empty = 0
    dropped_identical = 0
    chosen_chars = 0
    rejected_chars = 0

    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            rejected = (rejected_by_id.get(rec["id"]) or "").strip()
            chosen = rec["chosen"].strip()
            if not rejected:
                dropped_empty += 1
                continue
            if rejected == chosen:
                dropped_identical += 1
                continue
            out_row = {
                "id": rec["id"],
                "prompt_messages": rec["prompt_messages"],
                "chosen": chosen,
                "rejected": rejected,
                "meta": rec["meta"],
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            kept += 1
            chosen_chars += len(chosen)
            rejected_chars += len(rejected)

    return {
        "unwrapped_total": len(records),
        "kept": kept,
        "dropped_empty": dropped_empty,
        "dropped_identical": dropped_identical,
        "avg_chosen_chars": round(chosen_chars / max(kept, 1), 1),
        "avg_rejected_chars": round(rejected_chars / max(kept, 1), 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unwrap SFT jokes and generate negative samples from SFT checkpoint for DPO."
    )
    parser.add_argument("--base-model-id", default="google/gemma-4-E2B-it")
    parser.add_argument(
        "--sft-adapter",
        default="/content/training_runs/gemma4_e2b_joker/best_lora_adapter",
        help="Local path or HF repo ID of the trained SFT LoRA adapter.",
    )
    parser.add_argument("--sft-adapter-subfolder", default=None)
    parser.add_argument("--dataset-id", default="shahedm2001/persian-jokes-sft")
    parser.add_argument("--local-data-dir", default=None)
    parser.add_argument("--output-dir", default="/content/dpo_data/gemma4_e2b_joker")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        choices=["train", "validation", "test"],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max unwrapped records per split (for fast smoke tests).",
    )
    parser.add_argument("--push-dataset-id", default=None)
    parser.add_argument("--private-dataset", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--token", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = args.token or os.environ.get("HF_TOKEN")

    from transformers import set_seed

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_splits = load_sft_splits(
        dataset_id=args.dataset_id,
        local_data_dir=args.local_data_dir,
        token=token,
    )

    unwrapped_by_split: dict[str, list[dict[str, Any]]] = {}
    for split_name in args.splits:
        recs = unwrap_sft_conversations(raw_splits[split_name], split_name=split_name)
        if args.limit is not None:
            recs = recs[: args.limit]
        unwrapped_by_split[split_name] = recs
        print(
            f"Split '{split_name}': {len(raw_splits[split_name])} conversations -> "
            f"{len(recs)} unwrapped single-turn prompts"
        )

    model, tokenizer = load_base_and_adapter(
        base_model_id=args.base_model_id,
        adapter_path_or_repo=args.sft_adapter,
        adapter_subfolder=args.sft_adapter_subfolder,
        token=token,
    )
    tokenizer.padding_side = "left"

    summary: dict[str, Any] = {
        "base_model_id": args.base_model_id,
        "sft_adapter": args.sft_adapter,
        "dataset_id": args.dataset_id,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "splits": {},
    }

    for split_name, recs in unwrapped_by_split.items():
        cache_path = output_dir / f"{split_name}_cache.jsonl"
        rejected_by_id = generate_rejected_responses(
            model=model,
            tokenizer=tokenizer,
            records=recs,
            cache_path=cache_path,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            enable_thinking=args.enable_thinking,
        )
        split_stats = write_dpo_split(
            records=recs,
            rejected_by_id=rejected_by_id,
            output_path=output_dir / f"{split_name}.jsonl",
        )
        summary["splits"][split_name] = split_stats
        print(f"Split '{split_name}' summary: {split_stats}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved DPO dataset summary to {summary_path}")

    if args.push_dataset_id:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(
            repo_id=args.push_dataset_id,
            repo_type="dataset",
            private=args.private_dataset,
            exist_ok=True,
        )
        allow_patterns = [f"{s}.jsonl" for s in args.splits] + ["summary.json"]
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=args.push_dataset_id,
            repo_type="dataset",
            allow_patterns=allow_patterns,
            commit_message="Upload unwrapped Persian jokes DPO preference dataset",
        )
        print(f"Pushed DPO dataset to https://huggingface.co/datasets/{args.push_dataset_id}")


if __name__ == "__main__":
    main()
