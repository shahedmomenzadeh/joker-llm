#!/usr/bin/env python3
"""DPO fine-tuning entrypoint for Gemma 4 E2B initialized from an SFT LoRA checkpoint."""

from __future__ import annotations

import argparse
import collections
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import Trainer
except ImportError:  # pragma: no cover - local test fallback when transformers is absent

    class Trainer:  # type: ignore[no-redef]
        """Lightweight stand-in when transformers is not installed."""


try:
    from training.callbacks import (
        HFStepCheckpointCallback,
        JokeSampleEvalCallback,
        MetricsLoggerCallback,
    )
    from training.dpo_config import DPOTrainConfig
    from training.dpo_data import (
        DataCollatorForDPO,
        load_dpo_splits,
        prepare_dpo_datasets,
    )
    from training.train_gemma4_lora import sync_drive_backup, verify_lora_multimodal_safety
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from training.callbacks import (
        HFStepCheckpointCallback,
        JokeSampleEvalCallback,
        MetricsLoggerCallback,
    )
    from training.dpo_config import DPOTrainConfig
    from training.dpo_data import (
        DataCollatorForDPO,
        load_dpo_splits,
        prepare_dpo_datasets,
    )
    from training.train_gemma4_lora import sync_drive_backup, verify_lora_multimodal_safety


def compute_sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence summed and mean log-probabilities over non-masked label tokens."""
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"Logits shape {tuple(logits.shape[:2])} does not match labels shape {tuple(labels.shape)}."
        )

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss_mask = (shift_labels != -100).to(dtype=torch.float32)

    per_token_nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    per_token_logps = -per_token_nll * loss_mask
    sum_logps = per_token_logps.sum(dim=-1)
    token_counts = loss_mask.sum(dim=-1).clamp(min=1.0)
    mean_logps = sum_logps / token_counts
    return sum_logps, mean_logps


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
    label_smoothing: float = 0.0,
    policy_chosen_mean_logps: torch.Tensor | None = None,
    rpo_alpha: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute DPO (plus optional RPO NLL anchor) loss and batch preference metrics."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    losses = (
        -F.logsigmoid(logits) * (1.0 - label_smoothing)
        - F.logsigmoid(-logits) * label_smoothing
    )
    if rpo_alpha > 0.0 and policy_chosen_mean_logps is not None:
        losses = losses + rpo_alpha * (-policy_chosen_mean_logps)

    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    margins = chosen_rewards - rejected_rewards

    metrics = {
        "rewards/chosen": chosen_rewards.mean(),
        "rewards/rejected": rejected_rewards.mean(),
        "rewards/margins": margins.mean(),
        "rewards/accuracies": (margins > 0).float().mean(),
        "logps/chosen": policy_chosen_logps.detach().mean(),
        "logps/rejected": policy_rejected_logps.detach().mean(),
    }
    return losses.mean(), metrics


def load_dpo_model_and_tokenizer(cfg: DPOTrainConfig, token: str | None) -> tuple[Any, Any]:
    """Load Gemma 4 base model and dual SFT LoRA adapters ('default' trainable, 'ref' frozen)."""
    import transformers
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    tok_source = cfg.sft_adapter_id or cfg.base_model_id
    tok_kwargs: dict[str, Any] = {"token": token}
    if cfg.sft_adapter_id and cfg.sft_adapter_subfolder:
        tok_kwargs["subfolder"] = cfg.sft_adapter_subfolder

    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_source, **tok_kwargs)
    except Exception:
        try:
            proc = AutoProcessor.from_pretrained(tok_source, **tok_kwargs)
        except Exception:
            proc = AutoProcessor.from_pretrained(cfg.base_model_id, token=token)
        tokenizer = getattr(proc, "tokenizer", proc)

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
        base_model = model_cls.from_pretrained(cfg.base_model_id, **model_kwargs)
    except ValueError as exc:
        err_msg = str(exc)
        if "attn_implementation" in model_kwargs and (
            "does not support an attention implementation" in err_msg
            or "scaled_dot_product_attention" in err_msg
        ):
            model_kwargs.pop("attn_implementation", None)
            base_model = model_cls.from_pretrained(cfg.base_model_id, **model_kwargs)
        elif model_cls is not AutoModelForCausalLM:
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **model_kwargs)
        else:
            raise
    except Exception:
        if model_cls is not AutoModelForCausalLM:
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, **model_kwargs)
        else:
            raise

    if hasattr(base_model, "config") and hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False

    if cfg.load_in_4bit:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    peft_kwargs: dict[str, Any] = {"token": token}
    if cfg.sft_adapter_subfolder:
        peft_kwargs["subfolder"] = cfg.sft_adapter_subfolder

    model = PeftModel.from_pretrained(
        base_model,
        cfg.sft_adapter_id,
        adapter_name="default",
        is_trainable=True,
        **peft_kwargs,
    )
    model.load_adapter(
        cfg.sft_adapter_id,
        adapter_name="ref",
        is_trainable=False,
        **peft_kwargs,
    )
    model.set_adapter("default")

    verify_lora_multimodal_safety(model)
    model.print_trainable_parameters()
    return model, tokenizer


class Gemma4DPOTrainer(Trainer):
    """Custom Hugging Face Trainer implementing single-model dual-adapter DPO."""

    def __init__(
        self,
        *args: Any,
        beta: float = 0.1,
        rpo_alpha: float = 0.1,
        label_smoothing: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.beta = beta
        self.rpo_alpha = rpo_alpha
        self.label_smoothing = label_smoothing
        # Disable num_items_in_batch GA scaling assumption so Trainer divides loss by GA steps.
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False
        self._stored_metrics: dict[str, dict[str, list[float]]] = {
            "train": collections.defaultdict(list),
            "eval": collections.defaultdict(list),
        }

    def _forward_logps(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return compute_sequence_logps(outputs.logits, labels)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        unwrapped = model.module if hasattr(model, "module") else model
        was_training = model.training

        # 1. Frozen reference forward passes (deterministic eval mode, no grad).
        unwrapped.set_adapter("ref")
        model.eval()
        try:
            with torch.no_grad():
                ref_chosen_logps, _ = self._forward_logps(
                    model,
                    inputs["chosen_input_ids"],
                    inputs["chosen_attention_mask"],
                    inputs["chosen_labels"],
                )
                ref_rejected_logps, _ = self._forward_logps(
                    model,
                    inputs["rejected_input_ids"],
                    inputs["rejected_attention_mask"],
                    inputs["rejected_labels"],
                )
        finally:
            unwrapped.set_adapter("default")
            if was_training:
                model.train()

        # 2. Trainable policy forward passes.
        policy_chosen_logps, policy_chosen_mean_logps = self._forward_logps(
            model,
            inputs["chosen_input_ids"],
            inputs["chosen_attention_mask"],
            inputs["chosen_labels"],
        )
        policy_rejected_logps, _ = self._forward_logps(
            model,
            inputs["rejected_input_ids"],
            inputs["rejected_attention_mask"],
            inputs["rejected_labels"],
        )

        loss, metrics = compute_dpo_loss(
            policy_chosen_logps=policy_chosen_logps,
            policy_rejected_logps=policy_rejected_logps,
            ref_chosen_logps=ref_chosen_logps,
            ref_rejected_logps=ref_rejected_logps,
            beta=self.beta,
            label_smoothing=self.label_smoothing,
            policy_chosen_mean_logps=policy_chosen_mean_logps,
            rpo_alpha=self.rpo_alpha,
        )

        split_key = "train" if was_training else "eval"
        for k, v in metrics.items():
            self._stored_metrics[split_key][k].append(float(v.detach().cpu().item()))

        if return_outputs:
            return loss, {"metrics": metrics}
        return loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, return_outputs=False)
        return (loss.detach().mean(), None, None)

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        is_eval = any(k.startswith("eval_") for k in logs)
        split_key = "eval" if is_eval else "train"
        prefix = "eval_" if is_eval else ""

        stored = self._stored_metrics[split_key]
        if stored:
            for k, vals in list(stored.items()):
                if vals:
                    logs[f"{prefix}{k}"] = round(sum(vals) / len(vals), 4)
            stored.clear()

        super().log(logs, *args, **kwargs)

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        out = output_dir or self.args.output_dir
        os.makedirs(out, exist_ok=True)
        peft_cfg = getattr(self.model, "peft_config", None)
        if isinstance(peft_cfg, dict) and "default" in peft_cfg:
            self.model.save_pretrained(out, selected_adapters=["default"])
            tok = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
            if tok is not None:
                tok.save_pretrained(out)
        else:
            super()._save(output_dir=output_dir, state_dict=state_dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DPO on Gemma 4 E2B initialized from an SFT LoRA adapter."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--base-model-id", default=None)
    parser.add_argument("--sft-adapter-id", default=None)
    parser.add_argument("--sft-adapter-subfolder", default=None)
    parser.add_argument("--dpo-data-dir", default=None)
    parser.add_argument("--dpo-dataset-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--drive-backup-dir", default=None)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--rpo-alpha", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--hf-checkpoint-steps", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-push-to-hub", action="store_true")
    parser.add_argument("--private-hub", action="store_true")
    parser.add_argument("--report-to", nargs="+", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--token", default=None)
    return parser.parse_args()


def build_dpo_config(args: argparse.Namespace) -> DPOTrainConfig:
    """Merge DPO defaults, optional JSON config, and CLI overrides."""
    cfg = DPOTrainConfig.load(args.config) if args.config else DPOTrainConfig()
    overrides = {
        "base_model_id": args.base_model_id,
        "sft_adapter_id": args.sft_adapter_id,
        "sft_adapter_subfolder": args.sft_adapter_subfolder,
        "dpo_data_dir": args.dpo_data_dir,
        "dpo_dataset_id": args.dpo_dataset_id,
        "output_dir": args.output_dir,
        "drive_backup_dir": args.drive_backup_dir,
        "hub_model_id": args.hub_model_id,
        "beta": args.beta,
        "rpo_alpha": args.rpo_alpha,
        "label_smoothing": args.label_smoothing,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "hf_checkpoint_steps": args.hf_checkpoint_steps,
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

    if args.report_to is None and os.environ.get("WANDB_API_KEY") and "wandb" not in cfg.report_to:
        cfg.report_to.append("wandb")

    for warn in cfg.validate():
        print(f"[WARN] {warn}", file=sys.stderr)
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_dpo_config(args)
    token = args.token or os.environ.get("HF_TOKEN")

    from transformers import EarlyStoppingCallback, TrainingArguments, set_seed

    set_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "dpo_training_config.json")

    model, tokenizer = load_dpo_model_and_tokenizer(cfg, token=token)

    raw_splits = load_dpo_splits(
        dpo_data_dir=cfg.dpo_data_dir,
        dpo_dataset_id=cfg.dpo_dataset_id,
        token=token,
    )
    datasets_by_split, prep_summary = prepare_dpo_datasets(
        raw_splits=raw_splits,
        tokenizer=tokenizer,
        max_seq_length=cfg.max_seq_length,
        enable_thinking=cfg.enable_thinking,
    )
    print("DPO dataset preparation summary:")
    print(json.dumps(prep_summary, ensure_ascii=False, indent=2))

    collator = DataCollatorForDPO(
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=cfg.pad_to_multiple_of,
    )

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
        "label_names": ["chosen_labels", "rejected_labels"],
        "dataloader_pin_memory": torch.cuda.is_available(),
        "seed": cfg.seed,
    }

    ta_sig = inspect.signature(TrainingArguments.__init__)
    if "warmup_ratio" in ta_sig.parameters:
        ta_kwargs["warmup_ratio"] = cfg.warmup_ratio
    elif "warmup_steps" in ta_sig.parameters:
        ta_kwargs["warmup_steps"] = cfg.warmup_ratio
    if "eval_strategy" not in ta_sig.parameters and "evaluation_strategy" in ta_sig.parameters:
        ta_kwargs["evaluation_strategy"] = ta_kwargs.pop("eval_strategy")

    training_args = TrainingArguments(**ta_kwargs)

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
        hf_config_dict = {
            **cfg.to_dict(),
            "model_id": cfg.base_model_id,
            "dataset_id": cfg.dpo_dataset_id,
        }
        hf_cb = HFStepCheckpointCallback(
            hub_model_id=cfg.hub_model_id,
            hf_checkpoint_steps=cfg.hf_checkpoint_steps,
            output_dir=output_dir,
            tokenizer=tokenizer,
            config_dict=hf_config_dict,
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
        "beta": cfg.beta,
        "rpo_alpha": cfg.rpo_alpha,
        "label_smoothing": cfg.label_smoothing,
    }
    trainer_sig = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Gemma4DPOTrainer(**trainer_kwargs)

    resume_arg = args.resume_from_checkpoint
    if resume_arg == "auto":
        ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
        resume_arg = str(ckpts[-1]) if ckpts else None
        if resume_arg:
            print(f"Auto-resuming DPO from {resume_arg}")

    if not resume_arg:
        sample_cb.run_and_save(model=model, step=0)

    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    final_step = int(trainer.state.global_step)
    print(f"DPO finished at global_step={final_step}: {train_result.metrics}")

    test_metrics: dict[str, Any] | None = None
    if "test" in datasets_by_split and len(datasets_by_split["test"]) > 0:
        test_metrics = trainer.evaluate(
            eval_dataset=datasets_by_split["test"], metric_key_prefix="test"
        )
        (output_dir / "test_eval_results.json").write_text(
            json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("DPO Test Metrics:", json.dumps(test_metrics, ensure_ascii=False, indent=2))

    sample_cb.run_and_save(model=model, step=final_step)

    best_local_dir = output_dir / "best_dpo_lora_adapter"
    model.save_pretrained(str(best_local_dir), selected_adapters=["default"])
    tokenizer.save_pretrained(str(best_local_dir))
    print(f"Saved best DPO LoRA adapter to {best_local_dir}")

    if hf_cb is not None:
        hf_cb.push_final(
            model=model,
            step=final_step,
            test_metrics=test_metrics,
        )

    sync_drive_backup(output_dir, cfg.drive_backup_dir)


if __name__ == "__main__":
    main()
