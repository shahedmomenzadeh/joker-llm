#!/usr/bin/env python3
"""Prepare Persian SFT joke dataset using Gemma 4 (GGUF via llama-cpp-python) and upload to HF."""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

# Support both `python dataset_prep/generate_sft_gemma4.py` and `python -m dataset_prep.generate_sft_gemma4`.
try:
    from dataset_prep.clean_and_normalize import clean_and_deduplicate, load_jsonl, save_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clean_and_normalize import clean_and_deduplicate, load_jsonl, save_jsonl


MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "12b": ("ggml-org/gemma-4-12B-it-GGUF", "gemma-4-12B-it-Q4_K_M.gguf"),
    "26b": ("ggml-org/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-Q4_K_M.gguf"),
    "e4b": ("ggml-org/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf"),
}

VALID_STYLES = frozenset({"classic", "one_liner", "dialogue", "story"})
PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

GEMMA4_SYSTEM_PROMPT = """You are a Persian humor dataset annotator.
Given a Persian joke, generate ONE natural, realistic Persian user prompt that a human might type to ask an AI for a joke like this — WITHOUT spoiling or quoting the punchline.

Rules:
1. "topic_prompt": Write a short, natural Persian user request (6 to 20 words) grounded in the joke's topic, characters, setting, or mood (e.g., "یه جوک درباره دکتر و بیمار بگو", "از خونه مجردی و رفیق‌بازی یه چیز خنده‌دار تعریف کن", "یه تک‌خطی باحال درباره امتحان بگو").
2. NEVER include the punchline, ending, or verbatim multi-word phrases from the joke in "topic_prompt".
3. "style": Choose one of "classic", "one_liner", "dialogue", "story".
4. "is_nsfw": true if the joke contains explicit sexual content, severe profanity, or +18 themes; otherwise false.

Return STRICT JSON only:
{"topic_prompt": "...", "style": "one_liner", "is_nsfw": false}"""

SYSTEM_PROMPTS = [
    "تو یک دستیار شوخ‌طبع فارسی‌زبان هستی که جوک‌ها و لطیفه‌های بامزه تعریف می‌کنی.",
    "تو یک ربات طنزپرداز فارسی هستی. متناسب با درخواست کاربر یک جوک یا لطیفه خنده‌دار بگو.",
    "مثل یک دوست شوخ‌طبع فارسی‌زبان، جوک‌های طبیعی و خنده‌دار تعریف کن.",
    "تو متخصص لطیفه‌گویی و طنز فارسی هستی. مستقیم و روان جوک بگو.",
]

OPEN_ENDED_PROMPTS = [
    "یه جوک بگو بخندیم",
    "حوصلم سر رفته، یه چیز خنده‌دار بگو",
    "یک لطیفه تعریف کن",
    "یه جوک باحال بگو",
    "جوک داری؟ یه دونه بگو",
    "یه طنز خوب بگو روحیه‌م عوض شه",
    "بی‌حوصله‌ام، بخندون منو",
    "یه جوک خفن تعریف کن",
    "یه لطیفه بامزه بگو لطفا",
    "امروز خیلی جدی بودیم، یه جوک بگو",
]

ATTRIBUTE_PROMPTS: dict[str, list[str]] = {
    "short": [
        "یه جوک خیلی کوتاه و تک‌خطی بگو",
        "یک جمله طنز کوتاه بگو",
        "یه جوک مختصر و مفید تعریف کن",
        "وقت ندارم، یه جوک کوتاه بگو",
    ],
    "long": [
        "یه جوک داستانی و طولانی تعریف کن",
        "یه خاطره یا جوک باحال و مفصل بگو",
        "حوصله خوندن دارم، یه جوک طولانی و خنده‌دار بگو",
    ],
    "dialogue": [
        "یه جوک مکالمه‌ای و دیالوگی بگو",
        "یه جوک از اینا که دو نفر با هم حرف می‌زنن تعریف کن",
        "یه لطیفه گفتگو محور بگو",
    ],
    "nsfw": [
        "یه جوک +18 و بی‌سانسور بگو",
        "یه جوک بزرگسالانه و خفن تعریف کن",
        "یه جوک خاکی و بی‌ادبی بگو بخندیم",
    ],
    "clean": [
        "یه جوک مودبانه و بدون فحش بگو",
        "یه لطیفه سالم و خانوادگی تعریف کن",
        "یه جوک باحال بگو که بشه همه جا تعریف کرد",
    ],
    "medium": [
        "یه جوک معمولی و بامزه بگو",
        "یه لطیفه خوب و جمع‌وجور تعریف کن",
    ],
}

FOLLOWUP_GENERIC = [
    "باحال بود، یکی دیگه بگو",
    "خندیدم 😂 یه دونه دیگه بگو",
    "یکی دیگه تعریف کن",
    "دمت گرم، بعدی رو بگو",
    "ادامه بده، یه جوک دیگه بگو",
]

FOLLOWUP_BY_ATTR: dict[str, list[str]] = {
    "short": [
        "حالا یه کوتاه‌ترش رو بگو",
        "یه تک‌خطی کوتاه هم بگو",
    ],
    "long": [
        "حالا یه جوک داستانی و طولانی‌تر بگو",
        "یه دونه مفصل و داستانی تعریف کن",
    ],
    "clean": [
        "این دفعه یه جوک مودبانه بگو",
        "یه لطیفه سالم و بی‌سانسورم نباشه لطفا",
    ],
    "nsfw": [
        "حالا یه +18 بگو",
        "یه جوک خاکی‌ترش رو بگو",
    ],
}


def build_attribute_prompt(rec: dict[str, Any], rng: random.Random) -> str:
    """Select an objective attribute-conditioned Persian prompt for a joke."""
    candidates: list[str] = []
    bucket = rec.get("length_bucket", "medium")
    if bucket == "short":
        candidates.extend(ATTRIBUTE_PROMPTS["short"])
    elif bucket == "long":
        candidates.extend(ATTRIBUTE_PROMPTS["long"])
    else:
        candidates.extend(ATTRIBUTE_PROMPTS["medium"])

    if rec.get("is_dialogue") or rec.get("llm_style") == "dialogue":
        candidates.extend(ATTRIBUTE_PROMPTS["dialogue"])

    is_nsfw = bool(rec.get("llm_is_nsfw")) or bool(rec.get("is_nsfw_heuristic"))
    if is_nsfw:
        candidates.extend(ATTRIBUTE_PROMPTS["nsfw"])
    else:
        candidates.extend(ATTRIBUTE_PROMPTS["clean"])

    return rng.choice(candidates)


def is_valid_topic_prompt(prompt: str, joke_text: str) -> bool:
    """Validate that a generated topic_prompt is Persian, bounded, and non-leaky."""
    if not prompt or not isinstance(prompt, str):
        return False
    p = prompt.strip()
    if len(p) < 8 or len(p) > 160:
        return False
    if not PERSIAN_CHAR_RE.search(p):
        return False

    # Anti-leakage check: reject if prompt copies a 20+ char slice from the latter 45% (punchline).
    tail_start = max(0, int(len(joke_text) * 0.55))
    punchline_zone = re.sub(r"\s+", " ", joke_text[tail_start:]).strip()
    norm_prompt = re.sub(r"\s+", " ", p)
    if len(punchline_zone) >= 20:
        for i in range(0, len(punchline_zone) - 19):
            chunk = punchline_zone[i : i + 20]
            if chunk in norm_prompt:
                return False
    return True


def parse_llm_json(raw_output: str) -> dict[str, Any] | None:
    """Extract and parse JSON object from model output."""
    if not raw_output:
        return None
    text = raw_output.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = JSON_BLOCK_RE.search(text)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def mock_annotate_joke(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Fast deterministic mock annotation for local dry-runs without a GPU."""
    text = rec["text"]
    if "دکتر" in text or "شیاف" in text:
        topic = "یه جوک درباره دکتر و مریض بگو"
    elif "ترک" in text:
        topic = "یه جوک قدیمی و کلاسیک باحال بگو"
    elif "سوسک" in text or "حیوان" in text:
        topic = "یه جوک راجع به حیوانات یا سوسک بگو"
    elif "خونه" in text or "رفیق" in text or "دوست" in text:
        topic = "از رفیق‌بازی و دورهمی یه چیز خنده‌دار بگو"
    elif "امتحان" in text or "درس" in text or "دانشگاه" in text:
        topic = "یه جوک درباره درس و امتحان تعریف کن"
    else:
        topic = rng.choice(
            [
                "یه جوک روزمره و خودمونی بگو",
                "یه لطیفه باحال از اتفاقات روزمره تعریف کن",
                "یه شوخی بامزه درباره زندگی روزمره بگو",
            ]
        )

    style = "dialogue" if rec.get("is_dialogue") else ("one_liner" if len(text) < 120 else "classic")
    return {
        "topic_prompt": topic,
        "style": style,
        "is_nsfw": bool(rec.get("is_nsfw_heuristic")),
        "prompt_source": "mock_llm",
    }


def load_gemma4_model(
    model_preset: str,
    model_repo: str | None,
    model_file: str | None,
    model_path: Path | None,
    n_ctx: int,
    n_gpu_layers: int,
    n_batch: int,
) -> Any:
    """Download (if needed) and load a Gemma 4 GGUF model via llama-cpp-python."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    if model_path is not None:
        resolved_path = str(model_path)
    else:
        default_repo, default_file = MODEL_PRESETS[model_preset]
        repo = model_repo or default_repo
        filename = model_file or default_file
        print(f"Downloading/locating GGUF: {repo} / {filename} ...")
        resolved_path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            token=os.environ.get("HF_TOKEN"),
        )

    print(f"Loading model from {resolved_path} (n_gpu_layers={n_gpu_layers}, n_ctx={n_ctx}) ...")
    return Llama(
        model_path=resolved_path,
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
        n_batch=n_batch,
        verbose=False,
    )


def annotate_jokes_one_by_one(
    records: list[dict[str, Any]],
    cache_path: Path,
    mock_llm: bool,
    model_preset: str,
    model_repo: str | None,
    model_file: str | None,
    model_path: Path | None,
    n_ctx: int,
    n_gpu_layers: int,
    n_batch: int,
    temperature: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Run one-by-one Gemma 4 prompt generation with persistent JSONL resume cache."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in load_jsonl(cache_path):
            key = str(row.get("key", ""))
            if key:
                cache[key] = row
        print(f"Loaded {len(cache):,} cached annotations from {cache_path}")

    missing = [r for r in records if str(r.get("key", "")) not in cache]
    print(f"Jokes total: {len(records):,} | Cached: {len(records) - len(missing):,} | To generate: {len(missing):,}")

    if not missing:
        return cache

    rng = random.Random(seed)
    llm = None
    if not mock_llm:
        llm = load_gemma4_model(
            model_preset=model_preset,
            model_repo=model_repo,
            model_file=model_file,
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_batch=n_batch,
        )

    try:
        from tqdm import tqdm
        iterator = tqdm(missing, desc="Generating SFT prompts", unit="joke")
    except ImportError:
        iterator = missing

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf:
        for idx, rec in enumerate(iterator, start=1):
            key = str(rec.get("key", idx))
            joke_text = rec["text"]

            if mock_llm:
                ann = mock_annotate_joke(rec, rng)
            else:
                try:
                    resp = llm.create_chat_completion(
                        messages=[
                            {"role": "system", "content": GEMMA4_SYSTEM_PROMPT},
                            {"role": "user", "content": f"جوک:\n{joke_text}"},
                        ],
                        temperature=temperature,
                        max_tokens=160,
                        response_format={"type": "json_object"},
                    )
                    raw_content = resp["choices"][0]["message"]["content"]
                    parsed = parse_llm_json(raw_content)
                except Exception as exc:
                    print(f"[WARN] Inference failed for {key}: {exc}", file=sys.stderr)
                    parsed = None

                if parsed and is_valid_topic_prompt(str(parsed.get("topic_prompt", "")), joke_text):
                    style = str(parsed.get("style", "classic")).strip().lower()
                    if style not in VALID_STYLES:
                        style = "dialogue" if rec.get("is_dialogue") else "classic"
                    is_nsfw = bool(parsed.get("is_nsfw", rec.get("is_nsfw_heuristic", False)))
                    ann = {
                        "topic_prompt": str(parsed["topic_prompt"]).strip(),
                        "style": style,
                        "is_nsfw": is_nsfw,
                        "prompt_source": "gemma4",
                    }
                else:
                    ann = {
                        "topic_prompt": build_attribute_prompt(rec, rng),
                        "style": "dialogue" if rec.get("is_dialogue") else "classic",
                        "is_nsfw": bool(rec.get("is_nsfw_heuristic", False)),
                        "prompt_source": "fallback_attr",
                    }

            cache_row = {"key": key, **ann}
            cache[key] = cache_row
            cf.write(json.dumps(cache_row, ensure_ascii=False) + "\n")
            cf.flush()

            if "tqdm" not in sys.modules and idx % 100 == 0:
                print(f"Processed {idx}/{len(missing)} jokes...")

    return cache


def stratified_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split jokes deterministically into train/validation/test stratified by source_file."""
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_source[str(rec.get("source_file", "unknown"))].append(rec)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for _, group in sorted(by_source.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_test = max(1, int(round(n * test_ratio))) if n >= 20 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 20 else 0
        if n_test + n_val >= n:
            n_test = 0
            n_val = 0
        splits["test"].extend(shuffled[:n_test])
        splits["validation"].extend(shuffled[n_test : n_test + n_val])
        splits["train"].extend(shuffled[n_test + n_val :])

    for split_rows in splits.values():
        rng.shuffle(split_rows)
    return splits


def _make_followup_prompt(prev_rec: dict[str, Any], next_rec: dict[str, Any], rng: random.Random) -> str:
    """Pick a contextually natural Persian follow-up prompt between multi-turn jokes."""
    next_bucket = next_rec.get("length_bucket", "medium")
    prev_bucket = prev_rec.get("length_bucket", "medium")
    next_nsfw = bool(next_rec.get("llm_is_nsfw")) or bool(next_rec.get("is_nsfw_heuristic"))
    prev_nsfw = bool(prev_rec.get("llm_is_nsfw")) or bool(prev_rec.get("is_nsfw_heuristic"))

    if next_bucket == "short" and prev_bucket != "short":
        return rng.choice(FOLLOWUP_BY_ATTR["short"])
    if next_bucket == "long" and prev_bucket != "long":
        return rng.choice(FOLLOWUP_BY_ATTR["long"])
    if next_nsfw != prev_nsfw:
        return rng.choice(FOLLOWUP_BY_ATTR["nsfw"] if next_nsfw else FOLLOWUP_BY_ATTR["clean"])
    return rng.choice(FOLLOWUP_GENERIC)


def assemble_sft_conversations(
    split_records: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    seed: int = 42,
    multiturn_fraction: float = 0.15,
    system_prompt_prob: float = 0.70,
) -> list[dict[str, Any]]:
    """Build 4-tier hybrid SFT chat examples strictly from jokes inside one split."""
    rng = random.Random(seed)
    enriched: list[dict[str, Any]] = []
    for rec in split_records:
        key = str(rec.get("key", ""))
        ann = annotations.get(key, {})
        item = dict(rec)
        item["llm_topic_prompt"] = ann.get("topic_prompt")
        item["llm_style"] = ann.get("style", "classic")
        item["llm_is_nsfw"] = ann.get("is_nsfw", rec.get("is_nsfw_heuristic", False))
        item["prompt_source"] = ann.get("prompt_source", "fallback_attr")
        enriched.append(item)

    rng.shuffle(enriched)
    n_total = len(enriched)
    n_multi_jokes = int(round(n_total * multiturn_fraction)) if n_total >= 8 else 0

    multi_pool = enriched[:n_multi_jokes]
    single_pool = enriched[n_multi_jokes:]

    conversations: list[dict[str, Any]] = []

    # Tiers 1-3: Single-turn examples (~53% topic, ~23.5% attribute, ~23.5% open-ended of single pool
    # which corresponds to ~45% / ~20% / ~20% / ~15% overall).
    for rec in single_pool:
        roll = rng.random()
        has_valid_topic = bool(rec.get("llm_topic_prompt")) and rec.get("prompt_source") != "fallback_attr"
        if roll < 0.53 and has_valid_topic:
            user_text = rec["llm_topic_prompt"]
            tier = "tier1_topic_llm"
        elif roll < 0.765:
            user_text = build_attribute_prompt(rec, rng)
            tier = "tier2_attribute"
        else:
            user_text = rng.choice(OPEN_ENDED_PROMPTS)
            tier = "tier3_open_ended"

        messages: list[dict[str, str]] = []
        if rng.random() < system_prompt_prob:
            messages.append({"role": "system", "content": rng.choice(SYSTEM_PROMPTS)})
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": rec["text"]})

        conversations.append(
            {
                "messages": messages,
                "meta": {
                    "tier": tier,
                    "joke_keys": [rec.get("key")],
                    "source_files": [rec.get("source_file")],
                    "is_nsfw": bool(rec.get("llm_is_nsfw")),
                    "style": rec.get("llm_style"),
                },
            }
        )

    # Tier 4: Multi-turn conversations (chains of 2-4 distinct jokes within this split)
    idx = 0
    while idx < len(multi_pool):
        remaining = len(multi_pool) - idx
        if remaining <= 4:
            turn_count = remaining
        else:
            turn_count = rng.choice([2, 3, 3, 4])
        if turn_count == 1 and conversations:
            # Avoid 1-turn leftover in multi-turn tier; emit as open-ended single-turn.
            rec = multi_pool[idx]
            messages = []
            if rng.random() < system_prompt_prob:
                messages.append({"role": "system", "content": rng.choice(SYSTEM_PROMPTS)})
            messages.append({"role": "user", "content": rng.choice(OPEN_ENDED_PROMPTS)})
            messages.append({"role": "assistant", "content": rec["text"]})
            conversations.append(
                {
                    "messages": messages,
                    "meta": {
                        "tier": "tier3_open_ended",
                        "joke_keys": [rec.get("key")],
                        "source_files": [rec.get("source_file")],
                        "is_nsfw": bool(rec.get("llm_is_nsfw")),
                        "style": rec.get("llm_style"),
                    },
                }
            )
            break

        chunk = multi_pool[idx : idx + turn_count]
        idx += turn_count

        messages = []
        if rng.random() < system_prompt_prob:
            messages.append({"role": "system", "content": rng.choice(SYSTEM_PROMPTS)})

        first = chunk[0]
        first_prompt = (
            first["llm_topic_prompt"]
            if first.get("llm_topic_prompt") and rng.random() < 0.5
            else rng.choice(OPEN_ENDED_PROMPTS)
        )
        messages.append({"role": "user", "content": first_prompt})
        messages.append({"role": "assistant", "content": first["text"]})

        for prev_rec, next_rec in zip(chunk[:-1], chunk[1:]):
            messages.append({"role": "user", "content": _make_followup_prompt(prev_rec, next_rec, rng)})
            messages.append({"role": "assistant", "content": next_rec["text"]})

        conversations.append(
            {
                "messages": messages,
                "meta": {
                    "tier": "tier4_multiturn",
                    "joke_keys": [c.get("key") for c in chunk],
                    "source_files": [c.get("source_file") for c in chunk],
                    "is_nsfw": any(bool(c.get("llm_is_nsfw")) for c in chunk),
                    "turns": len(chunk),
                },
            }
        )

    rng.shuffle(conversations)
    return conversations


def build_sft_dataset_card(repo_id: str, stats: dict[str, Any], model_desc: str) -> str:
    """Create a Hugging Face dataset card README.md for the SFT dataset."""
    split_counts = stats.get("sft_splits", {})
    return f"""---
language:
- fa
task_categories:
- text-generation
tags:
- persian
- sft
- jokes
- chat
- gemma-4
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# {repo_id}

Persian Humor SFT dataset prepared from Telegram joke channels, cleaned/normalized (with inline emojis preserved), deduplicated with MinHash LSH, and enriched with diverse user prompts generated by `{model_desc}`.

## Splits

- **train**: {split_counts.get('train', {}).get('conversations', 0):,} conversations ({split_counts.get('train', {}).get('jokes', 0):,} jokes)
- **validation**: {split_counts.get('validation', {}).get('conversations', 0):,} conversations ({split_counts.get('validation', {}).get('jokes', 0):,} jokes)
- **test**: {split_counts.get('test', {}).get('conversations', 0):,} conversations ({split_counts.get('test', {}).get('jokes', 0):,} jokes)

## Prompt Diversity Strategy

- **Tier 1 (~45%)**: Grounded topic/situation Persian prompts generated one-by-one via Gemma 4 (without spoiling punchlines)
- **Tier 2 (~20%)**: Attribute-conditioned prompts (length, dialogue style, clean vs. +18)
- **Tier 3 (~20%)**: Open-ended conversational Persian requests
- **Tier 4 (~15%)**: Multi-turn 2–4 joke follow-up conversations

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}")
print(ds["train"][0]["messages"])
```
"""


def upload_sft_to_hub(
    output_dir: Path,
    repo_id: str,
    stats: dict[str, Any],
    model_desc: str,
    private: bool = False,
    token: str | None = None,
) -> None:
    """Upload train/validation/test JSONL files and dataset card to Hugging Face Hub."""
    from huggingface_hub import HfApi

    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    for split_name in ("train", "validation", "test"):
        local_file = output_dir / f"{split_name}.jsonl"
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=f"data/{split_name}.jsonl",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload SFT {split_name} split",
        )
        print(f"Uploaded {local_file} -> {repo_id}/data/{split_name}.jsonl")

    stats_file = output_dir / "dataset_stats.json"
    if stats_file.exists():
        api.upload_file(
            path_or_fileobj=str(stats_file),
            path_in_repo="dataset_stats.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload dataset_stats.json",
        )

    card = build_sft_dataset_card(repo_id, stats, model_desc)
    with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tmp:
        tmp.write(card)
        tmp_path = Path(tmp.name)
    try:
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Update SFT dataset card",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"Done! SFT dataset live at: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean Persian jokes, generate diverse SFT user prompts via Gemma 4 (llama-cpp-python), and upload to HF."
    )
    parser.add_argument(
        "--source-hf-repo",
        default=None,
        help="Optional Hugging Face dataset repo ID to download data/jokes.jsonl from.",
    )
    parser.add_argument(
        "--source-hf-file",
        default="data/jokes.jsonl",
        help="Filename inside --source-hf-repo (default: data/jokes.jsonl).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("extracted_jokes/jokes.jsonl"),
        help="Local input JSONL path (used when --source-hf-repo is not set).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sft_output"),
        help="Directory to write train.jsonl, validation.jsonl, test.jsonl, and dataset_stats.json.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("prompt_cache.jsonl"),
        help="Persistent JSONL cache path for one-by-one Gemma 4 prompt generation.",
    )
    parser.add_argument("--target-hf-repo", default=None, help="Target HF dataset repo ID for SFT upload.")
    parser.add_argument("--private", action="store_true", help="Make target HF repo private.")
    parser.add_argument("--skip-upload", action="store_true", help="Do not upload to Hugging Face.")
    parser.add_argument("--token", default=None, help="HF API token (defaults to HF_TOKEN).")

    # Model config
    parser.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESETS),
        default="12b",
        help="Gemma 4 GGUF preset for llama-cpp-python on L4 GPU (default: 12b).",
    )
    parser.add_argument("--model-repo", default=None, help="Override GGUF Hugging Face repo.")
    parser.add_argument("--model-file", default=None, help="Override GGUF filename.")
    parser.add_argument("--model-path", type=Path, default=None, help="Use a local GGUF file path.")
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--n-batch", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)

    # Cleaning & split config
    parser.add_argument("--min-chars", type=int, default=25)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--dedup-threshold", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Process only first N cleaned jokes (for testing).")
    parser.add_argument("--mock-llm", action="store_true", help="Mock Gemma 4 calls for fast local testing.")
    args = parser.parse_args()

    # 1. Load raw extracted jokes
    if args.source_hf_repo:
        from huggingface_hub import hf_hub_download

        print(f"Downloading {args.source_hf_file} from {args.source_hf_repo} ...")
        downloaded = hf_hub_download(
            repo_id=args.source_hf_repo,
            filename=args.source_hf_file,
            repo_type="dataset",
            token=args.token or os.environ.get("HF_TOKEN"),
        )
        raw_records = load_jsonl(Path(downloaded))
    else:
        raw_records = load_jsonl(args.input)

    # 2. Clean, normalize (preserving inline emojis), and near-deduplicate
    cleaned, clean_stats = clean_and_deduplicate(
        raw_records,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        dedup_threshold=args.dedup_threshold,
    )
    if args.limit is not None:
        cleaned = cleaned[: args.limit]
    print(f"Cleaned & deduplicated jokes: {len(cleaned):,} (from {len(raw_records):,} raw)")

    # 3. Annotate one-by-one with Gemma 4 (or mock)
    annotations = annotate_jokes_one_by_one(
        records=cleaned,
        cache_path=args.cache_path,
        mock_llm=args.mock_llm,
        model_preset=args.model_preset,
        model_repo=args.model_repo,
        model_file=args.model_file,
        model_path=args.model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_batch=args.n_batch,
        temperature=args.temperature,
        seed=args.seed,
    )

    # 4. Leak-free split BEFORE assembling single/multi-turn SFT conversations
    joke_splits = stratified_split(
        cleaned,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_stats: dict[str, Any] = {}
    for idx, split_name in enumerate(("train", "validation", "test")):
        split_jokes = joke_splits[split_name]
        convs = assemble_sft_conversations(
            split_records=split_jokes,
            annotations=annotations,
            seed=args.seed + idx,
        )
        save_jsonl(args.output_dir / f"{split_name}.jsonl", convs)
        tier_counts = collections.Counter(c["meta"]["tier"] for c in convs)
        split_stats[split_name] = {
            "jokes": len(split_jokes),
            "conversations": len(convs),
            "tiers": dict(tier_counts),
        }

    # Verify zero joke key overlap across splits
    split_key_sets = {
        s: {str(r.get("key")) for r in joke_splits[s]}
        for s in ("train", "validation", "test")
    }
    overlap_tv = len(split_key_sets["train"] & split_key_sets["validation"])
    overlap_tt = len(split_key_sets["train"] & split_key_sets["test"])
    overlap_vt = len(split_key_sets["validation"] & split_key_sets["test"])

    prompt_sources = collections.Counter(
        annotations[str(r.get("key"))].get("prompt_source")
        for r in cleaned
        if str(r.get("key")) in annotations
    )

    model_desc = (
        "mock-llm"
        if args.mock_llm
        else (str(args.model_path) if args.model_path else f"{args.model_repo or MODEL_PRESETS[args.model_preset][0]}")
    )

    full_stats = {
        "cleaning": clean_stats,
        "processed_jokes": len(cleaned),
        "prompt_sources": dict(prompt_sources),
        "sft_splits": split_stats,
        "split_key_overlaps": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
        "model": model_desc,
    }
    (args.output_dir / "dataset_stats.json").write_text(
        json.dumps(full_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(full_stats, ensure_ascii=False, indent=2))

    # 5. Upload to Hugging Face
    if args.target_hf_repo and not args.skip_upload:
        upload_sft_to_hub(
            output_dir=args.output_dir,
            repo_id=args.target_hf_repo,
            stats=full_stats,
            model_desc=model_desc,
            private=args.private,
            token=args.token,
        )
    else:
        print("Skipping Hugging Face upload (either --skip-upload set or --target-hf-repo omitted).")


if __name__ == "__main__":
    main()
