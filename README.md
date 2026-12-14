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

## Quickstart

### 1. Upload Extracted Jokes to Hugging Face (Local)

```bash
pip install huggingface_hub
huggingface-cli login
python dataset_prep/upload_raw_jokes.py \
  --input extracted_jokes/jokes.jsonl \
  --summary extracted_jokes/summary.json \
  --repo-id shahedmomenzadeh/persian-jokes-raw
```

### 2. Clean, Generate SFT Prompts with Gemma 4 & Upload (Colab L4 GPU)

Open [`dataset_prep/colab_gemma4_sft_prep.ipynb`](dataset_prep/colab_gemma4_sft_prep.ipynb) in Google Colab with an **L4 GPU**, or run directly:

```bash
pip install -r dataset_prep/requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124

python dataset_prep/generate_sft_gemma4.py \
  --source-hf-repo shahedmomenzadeh/persian-jokes-raw \
  --target-hf-repo shahedmomenzadeh/persian-jokes-sft \
  --model-preset 12b \
  --cache-path prompt_cache.jsonl
```

Model presets (`--model-preset`):
- `12b` (default, ~7.5GB): `ggml-org/gemma-4-12B-it-GGUF` (`gemma-4-12B-it-Q4_K_M.gguf`)
- `26b` (MoE 4B active, ~16.5GB): `ggml-org/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-Q4_K_M.gguf`)
- `e4b` (~5GB): `ggml-org/gemma-4-E4B-it-GGUF` (`gemma-4-E4B-it-Q4_K_M.gguf`)

### 3. Local Dry-Run (No GPU / No HF Upload)

```bash
python dataset_prep/clean_and_normalize.py --dry-run
python dataset_prep/generate_sft_gemma4.py --mock-llm --limit 300 --output-dir sft_dry_run --skip-upload
```
