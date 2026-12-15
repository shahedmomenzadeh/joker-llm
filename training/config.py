"""Configuration dataclass and CLI/serialization helpers for Gemma 4 E2B LoRA SFT."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


HUB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@dataclass
class TrainConfig:
    """All hyperparameters, paths, and Hub settings for Gemma 4 E2B LoRA training."""

    # Model & dataset
    model_id: str = "google/gemma-4-E2B-it"
    dataset_id: str = "shahedm2001/persian-jokes-sft"
    local_data_dir: str | None = None
    enable_thinking: bool = False
    max_seq_length: int = 1024
    load_in_4bit: bool = False
    attn_implementation: str | None = None

    # LoRA (strictly text backbone projections; multimodal towers excluded)
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    exclude_modules_regex: str = (
        r".*(vision_tower|audio_tower|embed_vision|embed_audio|"
        r"multi_modal_projector|vision_model|audio_model).*"
    )

    # Optimization & regularization (sized for 4,685 train convs on Colab A100)
    num_train_epochs: float = 3.0
    max_steps: int = -1
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch_fused"
    group_by_length: bool = True
    neftune_noise_alpha: float = 5.0
    early_stopping_patience: int = 3
    pad_to_multiple_of: int = 8
    seed: int = 42

    # Logging, evaluation & local/HF checkpointing
    output_dir: str = "training_runs/gemma4_e2b_joker"
    drive_backup_dir: str | None = None
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 3
    hf_checkpoint_steps: int = 50
    hub_model_id: str | None = "shahedm2001/gemma4-e2b-joker-lora"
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
        if self.max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be > 0, got {self.max_seq_length}")
        if self.per_device_train_batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("Batch size and gradient_accumulation_steps must be > 0.")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_r and lora_alpha must be > 0.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0.")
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
    def load(cls, path: Path | str) -> "TrainConfig":
        """Load configuration from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
