"""Training callbacks for metrics JSONL logging, live Persian probe generation, and HF step checkpointing."""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - local test fallback when transformers is absent

    class TrainerCallback:  # type: ignore[no-redef]
        """Lightweight stand-in when transformers is not installed."""


DEFAULT_PROBE_PROMPTS: list[dict[str, str]] = [
    {"tag": "open_ended", "prompt": "یه جوک باحال بگو بخندیم"},
    {"tag": "topic_doctor", "prompt": "یه جوک درباره دکتر و بیمار بگو"},
    {"tag": "short_oneliner", "prompt": "یه جوک خیلی کوتاه و تک‌خطی بگو"},
    {"tag": "dialogue", "prompt": "یه جوک مکالمه‌ای و دیالوگی تعریف کن"},
    {"tag": "clean_family", "prompt": "یه لطیفه مودبانه و خانوادگی بگو"},
    {"tag": "nsfw_18", "prompt": "یه جوک +18 و خاکی بگو"},
]

DEFAULT_SYSTEM_PROMPT = (
    "تو یک دستیار شوخ‌طبع فارسی‌زبان هستی که جوک‌ها و لطیفه‌های بامزه تعریف می‌کنی."
)


def safe_perplexity(loss: float | None) -> float | None:
    """Compute bounded perplexity from cross-entropy loss."""
    if loss is None or not math.isfinite(loss):
        return None
    return round(math.exp(min(loss, 20.0)), 4)


def _gpu_peak_vram_gb() -> float | None:
    """Return peak allocated CUDA VRAM in GB if CUDA is available."""
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def generate_probe_responses(
    model: Any,
    tokenizer: Any,
    probe_prompts: list[dict[str, str]],
    max_new_tokens: int = 180,
    temperature: float = 0.8,
    top_p: float = 0.9,
    enable_thinking: bool = False,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Generate responses for the fixed Persian probe suite with training state restored."""
    was_training = getattr(model, "training", False)
    model.eval()
    device = next(model.parameters()).device

    results: list[dict[str, str]] = []
    for item in probe_prompts:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": item["prompt"]})

        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
        }
        try:
            sig = inspect.signature(tokenizer.apply_chat_template)
            if "enable_thinking" in sig.parameters:
                kwargs["enable_thinking"] = enable_thinking
        except (TypeError, ValueError):
            pass

        encoded = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
        else:
            input_ids = encoded
            attention_mask = None

        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": getattr(tokenizer, "pad_token_id", None)
            or getattr(tokenizer, "eos_token_id", None),
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            out_ids = model.generate(**gen_kwargs)

        new_tokens = out_ids[0, input_ids.shape[1] :]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        results.append(
            {
                "tag": item["tag"],
                "prompt": item["prompt"],
                "response": reply,
            }
        )

    if was_training:
        model.train()
    return results


class MetricsLoggerCallback(TrainerCallback):
    """Logs structured train/eval metrics, perplexity, and VRAM to metrics_history.jsonl."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)
        self.metrics_path = self.output_dir / "metrics_history.jsonl"
        self.start_time = time.time()
        self.history: list[dict[str, Any]] = []

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or not getattr(state, "is_world_process_zero", True):
            return

        record: dict[str, Any] = {
            "step": int(getattr(state, "global_step", 0)),
            "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 4),
            "elapsed_sec": round(time.time() - self.start_time, 2),
        }
        for k, v in logs.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                record[k] = v

        if "loss" in logs and isinstance(logs["loss"], (int, float)):
            record["train_ppl"] = safe_perplexity(float(logs["loss"]))
        if "eval_loss" in logs and isinstance(logs["eval_loss"], (int, float)):
            record["eval_ppl"] = safe_perplexity(float(logs["eval_loss"]))

        peak_vram = _gpu_peak_vram_gb()
        if peak_vram is not None:
            record["peak_vram_gb"] = peak_vram

        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.history.append(record)


class JokeSampleEvalCallback(TrainerCallback):
    """Generates live Persian joke samples on fixed probes at step 0 and each evaluation."""

    def __init__(
        self,
        tokenizer: Any,
        output_dir: Path | str,
        probe_prompts: list[dict[str, str]] | None = None,
        max_new_tokens: int = 180,
        temperature: float = 0.8,
        top_p: float = 0.9,
        enable_thinking: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.samples_dir = Path(output_dir) / "eval_samples"
        self.probe_prompts = probe_prompts or DEFAULT_PROBE_PROMPTS
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.last_samples: list[dict[str, str]] = []
        self.last_step: int = -1

    def run_and_save(self, model: Any, step: int) -> list[dict[str, str]]:
        """Run probe generation, save JSON artifact, and optionally log W&B table."""
        samples = generate_probe_responses(
            model=model,
            tokenizer=self.tokenizer,
            probe_prompts=self.probe_prompts,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            enable_thinking=self.enable_thinking,
        )
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.samples_dir / f"step-{step}.json"
        out_path.write_text(
            json.dumps({"step": step, "samples": samples}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.last_samples = samples
        self.last_step = step

        print(f"\n=== Persian Probe Generations @ step {step} ===")
        for item in samples[:3]:
            print(f"[{item['tag']}] U: {item['prompt']}\n    A: {item['response']}\n")

        # Optional W&B table logging if wandb run is active
        wandb_mod = sys.modules.get("wandb")
        if wandb_mod is not None and getattr(wandb_mod, "run", None) is not None:
            try:
                table = wandb_mod.Table(columns=["step", "tag", "prompt", "response"])
                for item in samples:
                    table.add_data(step, item["tag"], item["prompt"], item["response"])
                wandb_mod.log({f"eval_samples/step_{step}": table}, step=step)
            except Exception as exc:
                print(f"[WARN] Failed to log W&B probe table: {exc}", file=sys.stderr)

        return samples

    def on_evaluate(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> None:
        if model is None or not getattr(state, "is_world_process_zero", True):
            return
        step = int(getattr(state, "global_step", 0))
        if step == self.last_step:
            return
        self.run_and_save(model=model, step=step)


def build_model_card(
    config_dict: dict[str, Any],
    best_step: int | None,
    best_eval_loss: float | None,
    test_metrics: dict[str, Any] | None,
    sample_outputs: list[dict[str, str]],
) -> str:
    """Create a rich Hugging Face Model Card README.md for the fine-tuned LoRA repo."""
    base_model = config_dict.get("model_id", "google/gemma-4-E2B-it")
    dataset_id = config_dict.get("dataset_id", "shahedm2001/persian-jokes-sft")
    hub_model_id = config_dict.get("hub_model_id", "shahedm2001/gemma4-e2b-joker-lora")
    best_ppl = safe_perplexity(best_eval_loss)

    from training.config import HUB_ID_PATTERN

    has_hub_dataset = bool(dataset_id and HUB_ID_PATTERN.match(str(dataset_id)))
    dataset_yaml = f"\ndatasets:\n- {dataset_id}" if has_hub_dataset else ""
    dataset_prose = (
        f"[`{dataset_id}`](https://huggingface.co/datasets/{dataset_id})"
        if has_hub_dataset
        else f"`{dataset_id or 'local-dataset'}`"
    )

    sample_md_lines: list[str] = []
    for item in sample_outputs:
        sample_md_lines.append(
            f"- **{item['tag']}** — *«{item['prompt']}»*\n\n  > {item['response'].replace(chr(10), ' ')}"
        )
    samples_block = "\n".join(sample_md_lines) if sample_md_lines else "_No probe samples recorded yet._"

    test_block = ""
    if test_metrics:
        test_loss = test_metrics.get("eval_loss") or test_metrics.get("test_loss")
        test_ppl = safe_perplexity(test_loss)
        test_block = f"\n- **Held-out Test Loss**: `{test_loss}` (PPL `{test_ppl}`)"

    return f"""---
base_model: {base_model}{dataset_yaml}
language:
- fa
library_name: peft
tags:
- gemma-4
- lora
- sft
- persian
- humor
- jokes
---

# {hub_model_id}

LoRA adapter fine-tuned from [`{base_model}`](https://huggingface.co/{base_model}) on {dataset_prose} for Persian humor & joke generation.

## Training Summary

- **LoRA Config**: `r={config_dict.get('lora_r')}`, `alpha={config_dict.get('lora_alpha')}`, `dropout={config_dict.get('lora_dropout')}`, text-only projections (`vision_tower` & `audio_tower` excluded)
- **Precision & Optimizer**: `bf16` + `adamw_torch_fused`, `lr={config_dict.get('learning_rate')}` (cosine), effective batch size `{int(config_dict.get('per_device_train_batch_size', 8)) * int(config_dict.get('gradient_accumulation_steps', 4))}`, NEFTune `alpha={config_dict.get('neftune_noise_alpha')}`
- **Loss Masking**: Exact assistant-only loss (`enable_thinking={config_dict.get('enable_thinking')}`)
- **Best Checkpoint**: Step `{best_step}` — Val Loss `{best_eval_loss}` (PPL `{best_ppl}`){test_block}

## Sample Generations (Best / Latest Step)

{samples_block}

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor

base_id = "{base_model}"
adapter_id = "{hub_model_id}"

processor = AutoProcessor.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

messages = [{{"role": "user", "content": "یه جوک باحال بگو"}}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
).to(model.device)
out = model.generate(**inputs, max_new_tokens=180, temperature=0.8, top_p=0.9, do_sample=True)
print(processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""


class HFStepCheckpointCallback(TrainerCallback):
    """Upload LoRA adapter checkpoints to Hugging Face Hub at fixed step intervals.

    Every ``hf_checkpoint_steps`` steps (and on ``on_train_end``):
      1. Saves LoRA adapter + processor/tokenizer + config + metrics + latest samples locally.
      2. Uploads to ``<hub_model_id>/checkpoints/step-<N>/`` with exponential backoff retries.
      3. Tracks lowest ``eval_loss`` and promotes the best adapter to repo root + updates ``README.md``.
    """

    def __init__(
        self,
        hub_model_id: str,
        hf_checkpoint_steps: int,
        output_dir: Path | str,
        tokenizer: Any,
        config_dict: dict[str, Any],
        metrics_callback: MetricsLoggerCallback | None = None,
        sample_callback: JokeSampleEvalCallback | None = None,
        private: bool = False,
        token: str | None = None,
        max_retries: int = 3,
        hf_api: Any = None,
    ) -> None:
        self.hub_model_id = hub_model_id
        self.hf_checkpoint_steps = hf_checkpoint_steps
        self.output_dir = Path(output_dir)
        self.staging_dir = self.output_dir / "hf_staging"
        self.tokenizer = tokenizer
        self.config_dict = config_dict
        self.metrics_callback = metrics_callback
        self.sample_callback = sample_callback
        self.private = private
        self.token = token or os.environ.get("HF_TOKEN")
        self.max_retries = max_retries
        self._hf_api = hf_api
        self._repo_created = False

        self.uploaded_steps: list[int] = []
        self.best_eval_loss: float | None = None
        self.best_step: int | None = None
        self.latest_eval_loss: float | None = None

    def _get_api(self) -> Any:
        if self._hf_api is None:
            from huggingface_hub import HfApi  # Lazy import

            self._hf_api = HfApi(token=self.token)
        if not self._repo_created:
            self._hf_api.create_repo(
                repo_id=self.hub_model_id,
                repo_type="model",
                private=self.private,
                exist_ok=True,
            )
            self._repo_created = True
        return self._hf_api

    def _upload_folder_with_retry(
        self, folder_path: Path, path_in_repo: str | None, commit_message: str
    ) -> bool:
        """Upload a staged folder to HF Hub with exponential backoff; never crash training."""
        for attempt in range(1, self.max_retries + 1):
            try:
                api = self._get_api()
                kwargs: dict[str, Any] = {
                    "folder_path": str(folder_path),
                    "repo_id": self.hub_model_id,
                    "repo_type": "model",
                    "commit_message": commit_message,
                }
                if path_in_repo:
                    kwargs["path_in_repo"] = path_in_repo
                api.upload_folder(**kwargs)
                return True
            except Exception as exc:
                wait_sec = 2 ** (attempt - 1)
                print(
                    f"[WARN] HF upload attempt {attempt}/{self.max_retries} failed "
                    f"({path_in_repo or 'root'}): {exc}",
                    file=sys.stderr,
                )
                if attempt < self.max_retries:
                    time.sleep(wait_sec)
        return False

    def _stage_adapter(self, model: Any, step: int, tag: str) -> Path:
        """Save LoRA adapter, tokenizer, config, metrics, and latest probe samples."""
        stage_path = self.staging_dir / tag
        if stage_path.exists():
            shutil.rmtree(stage_path)
        stage_path.mkdir(parents=True, exist_ok=True)

        peft_cfg = getattr(model, "peft_config", None)
        if isinstance(peft_cfg, dict) and len(peft_cfg) > 1 and "default" in peft_cfg:
            model.save_pretrained(str(stage_path), selected_adapters=["default"])
        else:
            model.save_pretrained(str(stage_path))
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(stage_path))

        (stage_path / "training_config.json").write_text(
            json.dumps(self.config_dict, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if self.metrics_callback and self.metrics_callback.metrics_path.exists():
            shutil.copy2(self.metrics_callback.metrics_path, stage_path / "metrics_history.jsonl")

        if self.sample_callback and self.sample_callback.last_samples:
            (stage_path / "eval_samples.json").write_text(
                json.dumps(
                    {
                        "step": self.sample_callback.last_step,
                        "samples": self.sample_callback.last_samples,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        meta = {
            "step": step,
            "latest_eval_loss": self.latest_eval_loss,
            "best_step": self.best_step,
            "best_eval_loss": self.best_eval_loss,
        }
        (stage_path / "checkpoint_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return stage_path

    def _promote_to_root(
        self, stage_path: Path, test_metrics: dict[str, Any] | None = None
    ) -> None:
        """Upload adapter + Model Card README.md to the HF repository root."""
        samples = self.sample_callback.last_samples if self.sample_callback else []
        card = build_model_card(
            config_dict=self.config_dict,
            best_step=self.best_step,
            best_eval_loss=self.best_eval_loss,
            test_metrics=test_metrics,
            sample_outputs=samples,
        )
        (stage_path / "README.md").write_text(card, encoding="utf-8")
        if test_metrics:
            (stage_path / "test_eval_results.json").write_text(
                json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        ok = self._upload_folder_with_retry(
            stage_path,
            path_in_repo=None,
            commit_message=f"Promote best LoRA checkpoint (step {self.best_step}, eval_loss={self.best_eval_loss})",
        )
        if ok:
            print(f"[HF] Promoted best checkpoint (step {self.best_step}) to {self.hub_model_id} root.")

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: dict[str, Any] | None = None,
        model: Any = None,
        **kwargs: Any,
    ) -> None:
        if not metrics or not getattr(state, "is_world_process_zero", True):
            return
        step = int(getattr(state, "global_step", 0))
        eval_loss = metrics.get("eval_loss")
        if isinstance(eval_loss, (int, float)) and math.isfinite(eval_loss):
            self.latest_eval_loss = round(float(eval_loss), 5)
            if self.best_eval_loss is None or self.latest_eval_loss < self.best_eval_loss:
                self.best_eval_loss = self.latest_eval_loss
                self.best_step = step

    def on_save(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        **kwargs: Any,
    ) -> None:
        if model is None or not getattr(state, "is_world_process_zero", True):
            return
        step = int(getattr(state, "global_step", 0))
        if step <= 0 or step in self.uploaded_steps:
            return
        if step % self.hf_checkpoint_steps != 0:
            return

        stage_path = self._stage_adapter(model, step=step, tag=f"step-{step}")
        ok = self._upload_folder_with_retry(
            stage_path,
            path_in_repo=f"checkpoints/step-{step}",
            commit_message=f"Checkpoint step {step} (eval_loss={self.latest_eval_loss})",
        )
        if ok:
            self.uploaded_steps.append(step)
            print(f"[HF] Uploaded checkpoint -> {self.hub_model_id}/checkpoints/step-{step}")
            if self.best_step == step:
                self._promote_to_root(stage_path)

    def push_final(
        self,
        model: Any,
        step: int,
        test_metrics: dict[str, Any] | None = None,
    ) -> None:
        """Upload final/best checkpoint and Model Card at the end of training."""
        if step not in self.uploaded_steps and step > 0:
            stage_path = self._stage_adapter(model, step=step, tag=f"step-{step}")
            ok = self._upload_folder_with_retry(
                stage_path,
                path_in_repo=f"checkpoints/step-{step}",
                commit_message=f"Final checkpoint step {step}",
            )
            if ok:
                self.uploaded_steps.append(step)
        else:
            stage_path = self._stage_adapter(model, step=step, tag="final")

        if self.best_step is None:
            self.best_step = step
        self._promote_to_root(stage_path, test_metrics=test_metrics)
