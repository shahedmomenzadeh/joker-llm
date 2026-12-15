"""Configuration dataclass and serialization helpers for Gemma 4 E2B DPO training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from training.config import HUB_ID_PATTERN


@dataclass
class DPOTrainConfig:
    """All hyperparameters, paths, and Hub settings for Gemma 4 E2B DPO training."""

    # Model & dataset
    base_model_id: str = "google/gemma-4-E2B-it"
    sft_adapter_id: str = "/content/training_runs/gemma4_e2b_joker/best_lora_adapter"
    sft_adapter_subfolder: str | None = None
    dpo_data_dir: str | None = "/content/dpo_data/gemma4_e2b_joker"
    dpo_dataset_id: str | None = None
    enable_thinking: bool = False
    max_seq_length: int = 1024
    attn_implementation: str | None = None
    load_in_4bit: bool = False

    # DPO objective & optimization
    beta: float = 0.1
    rpo_alpha: float = 0.1
    label_smoothing: float = 0.0
    num_train_epochs: float = 2.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch_fused"
    early_stopping_patience: int = 3
    pad_to_multiple_of: int = 8
    seed: int = 42

    # Logging, evaluation & local/HF checkpointing
    output_dir: str = "/content/training_runs/gemma4_e2b_joker_dpo"
    drive_backup_dir: str | None = None
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 3
    hf_checkpoint_steps: int = 50
    hub_model_id: str | None = "shahedm2001/gemma4-e2b-joker-dpo-lora"
    hub_private: bool = False
    push_to_hub: bool = True
    report_to: list[str] = field(default_factory=lambda: ["tensorboard"])

    # Probe evaluation generation settings
    eval_max_new_tokens: int = 180
    eval_temperature: float = 0.8
    eval_top_p: float = 0.9

    def validate(self) -> list[str]:
        """Validate configuration invariants and return non-fatal warning strings."""
        warnings: list[str] = []
        if not self.dpo_data_dir and not self.dpo_dataset_id:
            raise ValueError("Either dpo_data_dir or dpo_dataset_id must be provided.")
        if self.beta <= 0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.rpo_alpha < 0:
            raise ValueError(f"rpo_alpha must be >= 0, got {self.rpo_alpha}")
        if not (0.0 <= self.label_smoothing < 0.5):
            raise ValueError(
                f"label_smoothing must be in [0.0, 0.5), got {self.label_smoothing}"
            )
        if self.max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be > 0, got {self.max_seq_length}")
        if (
            self.per_device_train_batch_size <= 0
            or self.per_device_eval_batch_size <= 0
            or self.gradient_accumulation_steps <= 0
        ):
            raise ValueError("Batch sizes and gradient_accumulation_steps must be > 0.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.eval_steps <= 0 or self.save_steps <= 0 or self.logging_steps <= 0:
            raise ValueError("logging_steps, eval_steps, and save_steps must be > 0.")
        if self.hf_checkpoint_steps <= 0:
            raise ValueError("hf_checkpoint_steps must be > 0.")
        if self.push_to_hub:
            if not self.hub_model_id or not HUB_ID_PATTERN.match(self.hub_model_id):
                raise ValueError(
                    f"Invalid hub_model_id '{self.hub_model_id}'. Expected 'owner/repo_name'."
                )
        if self.hf_checkpoint_steps % self.save_steps != 0:
            warnings.append(
                f"hf_checkpoint_steps ({self.hf_checkpoint_steps}) is not a multiple of "
                f"save_steps ({self.save_steps}); HF uploads trigger on save/step boundaries."
            )
        if self.hf_checkpoint_steps % self.eval_steps != 0:
            warnings.append(
                f"hf_checkpoint_steps ({self.hf_checkpoint_steps}) is not aligned with "
                f"eval_steps ({self.eval_steps}); best-checkpoint tracking uses latest eval_loss."
            )
        return warnings

    def to_dict(self) -> dict[str, Any]:
        """Convert config to JSON-serializable dict."""
        return asdict(self)

    def save(self, path: Path | str) -> None:
        """Persist configuration to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "DPOTrainConfig":
        """Load configuration from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
