# joker-llm

Persian humor dataset extraction and SFT preparation pipeline for training a small joke-telling LLM.

## Repository Structure

- [`extract_jokes.py`](extract_jokes.py) — 4-stage Telegram channel export extractor (`raw_data/*.json` → `extracted_jokes/jokes.jsonl`).
- [`dataset_prep/`](dataset_prep/) — Dataset cleaning, Hugging Face upload, and Gemma 4 SFT prompt generation:
  - [`dataset_prep/clean_and_normalize.py`](dataset_prep/clean_and_normalize.py) — Unicode `NFKC` normalization (fixes Arabic Presentation Forms), Arabic→Persian letter/digit mapping, kashida & zero-width padding stripping (preserving valid intra-word ZWNJ and all inline emojis), trailing `🔞`/channel signature removal, and MinHash LSH near-deduplication.
  - [`dataset_prep/upload_raw_jokes.py`](dataset_prep/upload_raw_jokes.py) — Uploads raw extracted jokes JSONL + dataset card to Hugging Face Hub.
  - [`dataset_prep/generate_sft_gemma4.py`](dataset_prep/generate_sft_gemma4.py) — Runs cleaning, sends jokes one-by-one to Gemma 4 GGUF via `llama-cpp-python` (with persistent resume cache & anti-punchline-leakage validation), builds a leak-free 4-tier SFT dataset (`train` / `validation` / `test`), and uploads it to Hugging Face Hub.
  - [`dataset_prep/colab_gemma4_sft_prep.ipynb`](dataset_prep/colab_gemma4_sft_prep.ipynb) — Ready-to-run Google Colab L4 GPU notebook.
  - [`dataset_prep/requirements.txt`](dataset_prep/requirements.txt) — Python dependencies for Colab/remote GPU execution.
- [`training/`](training/) — Gemma 4 E2B (`google/gemma-4-E2B-it`) LoRA SFT training & evaluation framework for Colab A100:
  - [`training/config.py`](training/config.py) — `TrainConfig` dataclass, hyperparameters, validation, and JSON serialization.
  - [`training/data.py`](training/data.py) — Exact multi-turn assistant-only loss masking (`enable_thinking=False`), Tensor Core padded collator, and startup masking audit.
  - [`training/callbacks.py`](training/callbacks.py) — Structured `metrics_history.jsonl` + perplexity logger, 6-probe live Persian joke generator, and step-interval Hugging Face checkpointer (`checkpoints/step-<N>/` + best-checkpoint root promotion & Model Card).
  - [`training/train_gemma4_lora.py`](training/train_gemma4_lora.py) — Full `bf16` LoRA trainer (`sdpa`, `adamw_torch_fused`, NEFTune, multimodal tower exclusion verification, early stopping, and held-out test evaluation).
  - [`training/evaluate_and_merge.py`](training/evaluate_and_merge.py) — Held-out test loss/PPL evaluation, probe comparison, interactive chat, and LoRA weight merging.
  - [`training/colab_train_gemma4_a100.ipynb`](training/colab_train_gemma4_a100.ipynb) — Ready-to-run Google Colab A100 GPU notebook.
  - [`training/requirements.txt`](training/requirements.txt) — Training dependencies (`transformers>=5.5.0`, `peft`, `accelerate`, `datasets`, `tensorboard`, `wandb`, `bitsandbytes`).

## Quickstart

### 1. Upload Extracted Jokes to Hugging Face (Local)

```bash
pip install huggingface_hub
huggingface-cli login
python dataset_prep/upload_raw_jokes.py \
  --input extracted_jokes/jokes.jsonl \
  --summary extracted_jokes/summary.json \
  --repo-id shahedm2001/persian-jokes-raw
```

### 2. Clean, Generate SFT Prompts with Gemma 4 & Upload (Colab L4 GPU)

Open [`dataset_prep/colab_gemma4_sft_prep.ipynb`](dataset_prep/colab_gemma4_sft_prep.ipynb) in Google Colab with an **L4 GPU**, or run directly:

```bash
pip install -r dataset_prep/requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

python dataset_prep/generate_sft_gemma4.py \
  --source-hf-repo shahedm2001/persian-jokes-raw \
  --target-hf-repo shahedm2001/persian-jokes-sft \
  --model-preset 12b \
  --cache-path prompt_cache.jsonl
```

Model presets (`--model-preset`):
- `12b` (default, ~7.5GB): `ggml-org/gemma-4-12B-it-GGUF` (`gemma-4-12B-it-Q4_K_M.gguf`)
- `26b` (MoE 4B active, ~16.5GB): `ggml-org/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-Q4_K_M.gguf`)
- `e4b` (~5GB): `ggml-org/gemma-4-E4B-it-GGUF` (`gemma-4-E4B-it-Q4_K_M.gguf`)

### 3. Fine-Tune Gemma 4 E2B with LoRA (Colab A100 GPU)

Open [`training/colab_train_gemma4_a100.ipynb`](training/colab_train_gemma4_a100.ipynb) in Google Colab with an **A100 GPU** (accept the model license at `google/gemma-4-E2B-it` first, or pass `--model-id unsloth/gemma-4-E2B-it`), or run directly:

```bash
pip install -r training/requirements.txt

python -m training.train_gemma4_lora \
  --model-id google/gemma-4-E2B-it \
  --dataset-id shahedm2001/persian-jokes-sft \
  --hub-model-id shahedm2001/gemma4-e2b-joker-lora \
  --hf-checkpoint-steps 50 \
  --eval-steps 50 \
  --save-steps 50
```

Every `50` steps, the trainer evaluates validation loss/PPL, generates Persian samples on 6 probe prompts, and uploads LoRA weights + metrics + samples to `checkpoints/step-<N>/` on Hugging Face while promoting the lowest-`eval_loss` checkpoint and Model Card to the repo root.

### 4. Local Dry-Run & Tests

```bash
python dataset_prep/clean_and_normalize.py --dry-run
python dataset_prep/generate_sft_gemma4.py --mock-llm --limit 300 --output-dir sft_dry_run --skip-upload
python -m unittest discover -s training/tests -v
```
