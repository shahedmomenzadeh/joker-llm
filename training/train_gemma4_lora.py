#!/usr/bin/env python3
"""LoRA SFT training entrypoint for google/gemma-4-E2B-it on Colab A100."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

try:
    from training.callbacks import (
        HFStepCheckpointCallback,
        JokeSampleEvalCallback,
        MetricsLoggerCallback,
        safe_perplexity,
    )
    from training.config import TrainConfig
    from training.data import (
        DataCollatorForAssistantOnlySFT,
        audit_token_masking,
        load_sft_splits,
        prepare_sft_datasets,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from training.callbacks import (
        HFStepCheckpointCallback,
        JokeSampleEvalCallback,
        MetricsLoggerCallback,
        safe_perplexity,
    )
    from training.config import TrainConfig
    from training.data import (
        DataCollatorForAssistantOnlySFT,
        audit_token_masking,
        load_sft_splits,
        prepare_sft_datasets,
    )


UNSAFE_MULTIMODAL_RE = re.compile(
    r"(vision_tower|audio_tower|embed_vision|embed_audio|"
    r"multi_modal_projector|vision_model|audio_model|clippable)",
    re.IGNORECASE,
)


def find_unsafe_trainable_params(
    named_params: list[tuple[str, Any]],
    named_modules: list[tuple[str, Any]] | None = None,
) -> list[str]:
    """Return trainable parameter names that belong to vision/audio/clippable modules."""
    clippable_prefixes: set[str] = set()
    if named_modules:
        for mod_name, mod in named_modules:
            if "clippable" in type(mod).__name__.lower():
                clippable_prefixes.add(mod_name)

    unsafe: list[str] = []
    for pname, param in named_params:
        if not getattr(param, "requires_grad", False):
            continue
        if UNSAFE_MULTIMODAL_RE.search(pname):
            unsafe.append(pname)
            continue
        if any(pname.startswith(prefix + ".") for prefix in clippable_prefixes):
            unsafe.append(pname)
    return unsafe


def verify_lora_multimodal_safety(model: Any) -> None:
    """Assert that LoRA adapters are strictly on text-backbone projections."""
    unsafe = find_unsafe_trainable_params(
        list(model.named_parameters()),
        list(model.named_modules()),
    )
    if unsafe:
        raise RuntimeError(
            "Unsafe trainable parameters detected in multimodal/clippable modules: "
            + ", ".join(unsafe[:10])
        )


def attach_neftune_hook(model: Any, alpha: float) -> Any:
    """Attach NEFTune uniform noise hook to input embeddings during training."""
    if alpha <= 0:
        return None
    embed_layer = model.get_input_embeddings()
    if embed_layer is None:
        return None

    def _hook(module: Any, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        if module.training and isinstance(output, torch.Tensor) and output.ndim == 3:
            dims = torch.tensor(output.size(1) * output.size(2), device=output.device, dtype=output.dtype)
            mag = alpha / torch.sqrt(dims)
            noise = torch.empty_like(output).uniform_(-1.0, 1.0) * mag
            return output + noise
        return output

    return embed_layer.register_forward_hook(_hook)


def load_model_and_tokenizer(cfg: TrainConfig, token: str | None) -> tuple[Any, Any]:
    """Load Gemma 4 E2B model and tokenizer with A100 bf16 + SDPA defaults."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    # Load tokenizer (prefer AutoTokenizer; fall back to AutoProcessor.tokenizer if needed)
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, token=token)
    except Exception:
        processor = AutoProcessor.from_pretrained(cfg.model_id, token=token)
        tokenizer = getattr(processor, "tokenizer", processor)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "token": token,
    }
    if cfg.attn_implementation and cfg.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = cfg.attn_implementation

    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        model_kwargs["dtype"] = torch.bfloat16 if use_bf16 else torch.float16

    model_cls = getattr(transformers, "AutoModelForMultimodalLM", AutoModelForCausalLM)
    try:
        model = model_cls.from_pretrained(cfg.model_id, **model_kwargs)
    except ValueError as exc:
        err_msg = str(exc)
        if "attn_implementation" in model_kwargs and (
            "does not support an attention implementation" in err_msg
            or "scaled_dot_product_attention" in err_msg
        ):
            print(
                f"[WARN] attn_implementation={model_kwargs['attn_implementation']!r} unsupported by "
                "one or more sub-models; retrying with auto attention selection.",
                file=sys.stderr,
            )
            model_kwargs.pop("attn_implementation", None)
            model = model_cls.from_pretrained(cfg.model_id, **model_kwargs)
        elif model_cls is not AutoModelForCausalLM:
            model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)
        else:
            raise
    except Exception as exc:
        err_msg = str(exc)
        if "401" in err_msg or "403" in err_msg or "gated" in err_msg.lower():
            raise RuntimeError(
                f"Access denied for '{cfg.model_id}'. Accept the Gemma license on Hugging Face "
                "and set HF_TOKEN, or pass --model-id unsloth/gemma-4-E2B-it."
            ) from exc
        if model_cls is not AutoModelForCausalLM:
            model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)
        else:
            raise

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    return model, tokenizer


def apply_lora(model: Any, cfg: TrainConfig) -> Any:
    """Wrap model with text-only LoRA adapters and verify multimodal exclusion."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_kwargs: dict[str, Any] = {
        "r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "target_modules": cfg.target_modules,
        "lora_dropout": cfg.lora_dropout,
        "bias": cfg.lora_bias,
        "task_type": "CAUSAL_LM",
    }
    try:
        sig = inspect.signature(LoraConfig.__init__)
        if "exclude_modules" in sig.parameters:
            lora_kwargs["exclude_modules"] = cfg.exclude_modules_regex
    except (TypeError, ValueError):
        pass

    peft_config = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, peft_config)
    verify_lora_multimodal_safety(model)
    model.print_trainable_parameters()
    return model


def sync_drive_backup(output_dir: Path, drive_backup_dir: str | None) -> None:
    """Mirror key logs and latest local checkpoint to Google Drive if configured."""
    if not drive_backup_dir:
        return
    dst = Path(drive_backup_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("training_config.json", "metrics_history.jsonl", "test_eval_results.json"):
        src = output_dir / fname
        if src.exists():
            shutil.copy2(src, dst / fname)
    samples_src = output_dir / "eval_samples"
    if samples_src.exists():
        shutil.copytree(samples_src, dst / "eval_samples", dirs_exist_ok=True)
    ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        latest = ckpts[-1]
        shutil.copytree(latest, dst / latest.name, dirs_exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune google/gemma-4-E2B-it with LoRA on Persian Jokes SFT."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file.")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--local-data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--drive-backup-dir", default=None)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--hf-checkpoint-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--neftune-alpha", type=float, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-push-to-hub", action="store_true")
    parser.add_argument("--private-hub", action="store_true")
    parser.add_argument("--report-to", nargs="+", default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to local checkpoint or 'auto' to resume from latest checkpoint-* in output_dir.",
    )
    parser.add_argument("--token", default=None, help="HF token (defaults to HF_TOKEN env var).")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainConfig:
    """Merge defaults, optional JSON config, and CLI overrides."""
    cfg = TrainConfig.load(args.config) if args.config else TrainConfig()
    overrides = {
        "model_id": args.model_id,
        "dataset_id": args.dataset_id,
        "local_data_dir": args.local_data_dir,
        "output_dir": args.output_dir,
        "drive_backup_dir": args.drive_backup_dir,
        "hub_model_id": args.hub_model_id,
        "hf_checkpoint_steps": args.hf_checkpoint_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "logging_steps": args.logging_steps,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_length": args.max_seq_length,
        "neftune_noise_alpha": args.neftune_alpha,
        "report_to": args.report_to,
    }
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)
    if args.load_in_4bit:
        cfg.load_in_4bit = True
    if args.no_push_to_hub:
        cfg.push_to_hub = False
    if args.private_hub:
        cfg.hub_private = True

    # Auto-enable W&B if WANDB_API_KEY is present and user kept default report_to.
    if args.report_to is None and os.environ.get("WANDB_API_KEY") and "wandb" not in cfg.report_to:
        cfg.report_to.append("wandb")

    for warn in cfg.validate():
        print(f"[WARN] {warn}", file=sys.stderr)
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    token = args.token or os.environ.get("HF_TOKEN")

    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={torch.cuda.is_bf16_supported()}")
    else:
        print("[WARN] CUDA not detected; running on CPU.", file=sys.stderr)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "training_config.json")

    # 1. Load model, tokenizer, and LoRA
    model, tokenizer = load_model_and_tokenizer(cfg, token=token)
    model = apply_lora(model, cfg)

    # 2. Load & tokenize/mask SFT splits
    raw_splits = load_sft_splits(
        dataset_id=cfg.dataset_id,
        local_data_dir=cfg.local_data_dir,
        token=token,
    )
    datasets_by_split, prep_summary = prepare_sft_datasets(
        raw_splits=raw_splits,
        tokenizer=tokenizer,
        max_seq_length=cfg.max_seq_length,
        enable_thinking=cfg.enable_thinking,
    )
    print("Tokenization & masking summary:")
    print(json.dumps(prep_summary, ensure_ascii=False, indent=2))

    audit = audit_token_masking(datasets_by_split["train"], tokenizer=tokenizer, num_samples=2)
    print(f"Masking audit passed (trained_token_ratio={audit['trained_token_ratio']})")
    for prev in audit["previews"]:
        print(f"  Sample {prev['index']} ({prev['trained_tokens']}/{prev['total_tokens']} trained):")
        print(f"    MASKED : {prev['masked_preview'][:120]!r}")
        print(f"    TRAINED: {prev['trained_preview'][:120]!r}")

    collator = DataCollatorForAssistantOnlySFT(
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=cfg.pad_to_multiple_of,
    )

    # 3. Build TrainingArguments (handle transformers v5 API cleanly)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "weight_decay": cfg.weight_decay,
        "max_grad_norm": cfg.max_grad_norm,
        "optim": cfg.optim,
        "bf16": use_bf16,
        "fp16": torch.cuda.is_available() and not use_bf16,
        "tf32": torch.cuda.is_available(),
        "length_column_name": "length",
        "logging_steps": cfg.logging_steps,
        "logging_first_step": True,
        "eval_strategy": "steps",
        "eval_steps": cfg.eval_steps,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": cfg.report_to,
        "remove_unused_columns": False,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "seed": cfg.seed,
    }

    ta_sig = inspect.signature(TrainingArguments.__init__)
    if "warmup_ratio" in ta_sig.parameters:
        ta_kwargs["warmup_ratio"] = cfg.warmup_ratio
    elif "warmup_steps" in ta_sig.parameters:
        ta_kwargs["warmup_steps"] = cfg.warmup_ratio

    if "group_by_length" in ta_sig.parameters:
        ta_kwargs["group_by_length"] = cfg.group_by_length
    elif "train_sampling_strategy" in ta_sig.parameters and cfg.group_by_length:
        ta_kwargs["train_sampling_strategy"] = "group_by_length"

    neftune_hook_handle = None
    if "neftune_noise_alpha" in ta_sig.parameters:
        ta_kwargs["neftune_noise_alpha"] = cfg.neftune_noise_alpha
    else:
        neftune_hook_handle = attach_neftune_hook(model, cfg.neftune_noise_alpha)

    if "eval_strategy" not in ta_sig.parameters and "evaluation_strategy" in ta_sig.parameters:
        ta_kwargs["evaluation_strategy"] = ta_kwargs.pop("eval_strategy")

    training_args = TrainingArguments(**ta_kwargs)

    # 4. Callbacks
    metrics_cb = MetricsLoggerCallback(output_dir=output_dir)
    sample_cb = JokeSampleEvalCallback(
        tokenizer=tokenizer,
        output_dir=output_dir,
        max_new_tokens=cfg.eval_max_new_tokens,
        temperature=cfg.eval_temperature,
        top_p=cfg.eval_top_p,
        enable_thinking=cfg.enable_thinking,
    )
    callbacks: list[Any] = [
        metrics_cb,
        sample_cb,
        EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience),
    ]

    hf_cb: HFStepCheckpointCallback | None = None
    if cfg.push_to_hub and cfg.hub_model_id:
        hf_cb = HFStepCheckpointCallback(
            hub_model_id=cfg.hub_model_id,
            hf_checkpoint_steps=cfg.hf_checkpoint_steps,
            output_dir=output_dir,
            tokenizer=tokenizer,
            config_dict=cfg.to_dict(),
            metrics_callback=metrics_cb,
            sample_callback=sample_cb,
            private=cfg.hub_private,
            token=token,
        )
        callbacks.append(hf_cb)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": datasets_by_split["train"],
        "eval_dataset": datasets_by_split["validation"],
        "data_collator": collator,
        "callbacks": callbacks,
    }
    trainer_sig = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    # 5. Step-0 baseline sample generation
    resume_arg = args.resume_from_checkpoint
    if resume_arg == "auto":
        ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
        resume_arg = str(ckpts[-1]) if ckpts else None
        if resume_arg:
            print(f"Auto-resuming from {resume_arg}")

    if not resume_arg:
        sample_cb.run_and_save(model=model, step=0)

    # 6. Train
    try:
        train_result = trainer.train(resume_from_checkpoint=resume_arg)
    finally:
        if neftune_hook_handle is not None:
            neftune_hook_handle.remove()

    final_step = int(trainer.state.global_step)
    print(f"Training finished at global_step={final_step}: {train_result.metrics}")

    # 7. Held-out test evaluation on best loaded checkpoint
    test_metrics = trainer.evaluate(eval_dataset=datasets_by_split["test"], metric_key_prefix="test")
    test_loss = test_metrics.get("test_loss")
    test_metrics["test_ppl"] = safe_perplexity(test_loss)
    (output_dir / "test_eval_results.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Held-out Test Metrics:", json.dumps(test_metrics, ensure_ascii=False, indent=2))

    # Generate final probe samples on best model
    sample_cb.run_and_save(model=model, step=final_step)

    # Save final local adapter
    best_local_dir = output_dir / "best_lora_adapter"
    model.save_pretrained(str(best_local_dir))
    tokenizer.save_pretrained(str(best_local_dir))
    print(f"Saved best LoRA adapter to {best_local_dir}")

    # Upload final/best checkpoint + Model Card to HF Hub
    if hf_cb is not None:
        hf_cb.push_final(
            model=model,
            step=final_step,
            test_metrics={"eval_loss": test_loss, **test_metrics},
        )

    sync_drive_backup(output_dir, cfg.drive_backup_dir)


if __name__ == "__main__":
    main()
