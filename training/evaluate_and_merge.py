#!/usr/bin/env python3
"""Evaluate a Gemma 4 E2B LoRA checkpoint, compare against base, or merge weights."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

try:
    from training.callbacks import DEFAULT_PROBE_PROMPTS, generate_probe_responses, safe_perplexity
    from training.data import DataCollatorForAssistantOnlySFT, load_sft_splits, prepare_sft_datasets
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from training.callbacks import DEFAULT_PROBE_PROMPTS, generate_probe_responses, safe_perplexity
    from training.data import DataCollatorForAssistantOnlySFT, load_sft_splits, prepare_sft_datasets


def load_base_and_adapter(
    base_model_id: str,
    adapter_path_or_repo: str | None,
    adapter_subfolder: str | None,
    token: str | None,
) -> tuple[Any, Any]:
    """Load Gemma 4 base model, tokenizer, and optional PEFT LoRA adapter."""
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    tok_source = adapter_path_or_repo or base_model_id
    tok_kwargs: dict[str, Any] = {"token": token}
    if adapter_subfolder and adapter_path_or_repo:
        tok_kwargs["subfolder"] = adapter_subfolder

    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_source, **tok_kwargs)
    except Exception:
        try:
            proc = AutoProcessor.from_pretrained(tok_source, **tok_kwargs)
        except Exception:
            proc = AutoProcessor.from_pretrained(base_model_id, token=token)
        tokenizer = getattr(proc, "tokenizer", proc)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_kwargs = {
        "torch_dtype": torch.bfloat16 if use_bf16 else torch.float16,
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "token": token,
    }
    model_cls = getattr(transformers, "AutoModelForMultimodalLM", AutoModelForCausalLM)
    try:
        base_model = model_cls.from_pretrained(base_model_id, **model_kwargs)
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)

    if not adapter_path_or_repo:
        return base_model, tokenizer

    peft_kwargs: dict[str, Any] = {"token": token}
    if adapter_subfolder:
        peft_kwargs["subfolder"] = adapter_subfolder
    model = PeftModel.from_pretrained(base_model, adapter_path_or_repo, **peft_kwargs)
    return model, tokenizer


def evaluate_test_loss(
    model: Any,
    tokenizer: Any,
    dataset_id: str | None,
    local_data_dir: str | None,
    max_seq_length: int,
    token: str | None,
) -> dict[str, Any]:
    """Compute held-out test split cross-entropy loss and perplexity."""
    from torch.utils.data import DataLoader

    splits = load_sft_splits(dataset_id=dataset_id, local_data_dir=local_data_dir, token=token)
    prepared, _ = prepare_sft_datasets(
        {"test": splits["test"]}, tokenizer=tokenizer, max_seq_length=max_seq_length
    )
    collator = DataCollatorForAssistantOnlySFT(pad_token_id=tokenizer.pad_token_id)
    loader = DataLoader(prepared["test"], batch_size=8, shuffle=False, collate_fn=collator)

    model.eval()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            active_tokens = int((batch["labels"] != -100).sum().item())
            if active_tokens == 0:
                continue
            outputs = model(**batch)
            total_loss += float(outputs.loss.item()) * active_tokens
            total_tokens += active_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return {
        "test_examples": len(prepared["test"]),
        "test_tokens": total_tokens,
        "test_loss": round(avg_loss, 5),
        "test_ppl": safe_perplexity(avg_loss),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate, interactively test, or merge Gemma 4 E2B LoRA.")
    parser.add_argument("--base-model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter", default=None, help="HF repo ID or local path to LoRA adapter.")
    parser.add_argument("--adapter-subfolder", default=None, help="e.g. checkpoints/step-150")
    parser.add_argument("--dataset-id", default="shahedm2001/persian-jokes-sft")
    parser.add_argument("--local-data-dir", default=None)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--eval-test", action="store_true", help="Compute held-out test loss & PPL.")
    parser.add_argument("--probes", action="store_true", help="Generate responses for the 6 probe prompts.")
    parser.add_argument("--interactive", action="store_true", help="Start interactive Persian joke chat.")
    parser.add_argument("--merge-output", type=Path, default=None, help="Save merged bf16 model locally.")
    parser.add_argument("--push-merged-repo", default=None, help="Push merged model to HF Hub repo.")
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    model, tokenizer = load_base_and_adapter(
        base_model_id=args.base_model_id,
        adapter_path_or_repo=args.adapter,
        adapter_subfolder=args.adapter_subfolder,
        token=token,
    )

    if args.eval_test:
        metrics = evaluate_test_loss(
            model=model,
            tokenizer=tokenizer,
            dataset_id=args.dataset_id,
            local_data_dir=args.local_data_dir,
            max_seq_length=args.max_seq_length,
            token=token,
        )
        print("=== Held-out Test Evaluation ===")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.probes or (not args.eval_test and not args.interactive and not args.merge_output and not args.push_merged_repo):
        samples = generate_probe_responses(model=model, tokenizer=tokenizer, probe_prompts=DEFAULT_PROBE_PROMPTS)
        print("=== Persian Probe Generations ===")
        for item in samples:
            print(f"[{item['tag']}] U: {item['prompt']}\n    A: {item['response']}\n")

    if args.interactive:
        print("Interactive Persian Joke Chat (type 'exit' to quit):")
        while True:
            user_prompt = input("\nYou: ").strip()
            if not user_prompt or user_prompt.lower() in {"exit", "quit"}:
                break
            res = generate_probe_responses(
                model=model,
                tokenizer=tokenizer,
                probe_prompts=[{"tag": "user", "prompt": user_prompt}],
            )
            print(f"Joker: {res[0]['response']}")

    if args.merge_output or args.push_merged_repo:
        if not args.adapter:
            raise ValueError("--adapter must be specified to merge LoRA weights.")
        print("Merging LoRA weights into base model...")
        merged = model.merge_and_unload()
        if args.merge_output:
            args.merge_output.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(args.merge_output))
            tokenizer.save_pretrained(str(args.merge_output))
            print(f"Saved merged model to {args.merge_output}")
        if args.push_merged_repo:
            merged.push_to_hub(args.push_merged_repo, token=token)
            tokenizer.push_to_hub(args.push_merged_repo, token=token)
            print(f"Pushed merged model to https://huggingface.co/{args.push_merged_repo}")


if __name__ == "__main__":
    main()
