#!/usr/bin/env python3
"""4-stage Persian Telegram joke extraction pipeline with LLM backup and resume."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

LAUGH_EMOJIS = frozenset({"😂", "🤣", "😁", "😆", "😹"})
BLOCKED_ENTITIES = frozenset({"link", "text_link", "phone", "bot_command"})
VALID_CATEGORIES = frozenset({"joke", "one_liner", "ad", "chatter", "news", "other"})

AD_OR_META_PATTERN = re.compile(
    r"(تعرفه\s*تبلیغ|ادمین\s*(فعال|نیاز|میخوا|می‌خوا|شدن)|جهت\s*تبادل|کانال\s*دوم|"
    r"لفت\s*بده|ری\s*اکشن|امروز\s*جوک\s*نداریم|پروکسی|فیلترشکن|کانفیگ|وی\s*پی\s*ان|"
    r"\bvpn\b|#فکت_قومیتی|چالش\s*(تموم|شروع)|"
    r"^(سلام|درود)?\s*(صبح|شب|عصر|ظهر)\s*(زیباتون\s*)?بخیر)",
    re.IGNORECASE,
)

CLASSIC_JOKE_PATTERN = re.compile(
    r"(میگه|می‌گه|میگن|می‌گن|میپرسن|می‌پرسن|میپرسه|می‌پرسه|پرسید|گفت\s*:|"
    r"میدونی|می‌دونی|یه روز|یک روز|به\s+\S+\s+میگن|از\s+\S+\s+میپرسن|"
    r"میره\s+|یارو\s+|طرف\s+)"
)

ALPHA_NUM_PERSIAN_RE = re.compile(r"[\u0600-\u06FFa-zA-Z0-9]")
CORE_STRIP_RE = re.compile(r"[^\u0600-\u06FFa-zA-Z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")

SYSTEM_PROMPT = """You are a Persian humor and Telegram content classifier.
For each input message (given with its "key" and "text"), decide whether it is a joke ("is_joke": true) or not ("is_joke": false).

Mark "is_joke": true ONLY if the message is:
- "joke": a classic Persian narrative/dialogue joke or setup-punchline joke, OR
- "one_liner": a genuinely humorous/witty tweet-style one-liner meant to make readers laugh.

Mark "is_joke": false if the message is:
- "ad": advertisement, channel promo, admin recruitment, cross-promo, VPN/proxy promo, tariff.
- "chatter": admin announcement, greeting ("سلام صبح بخیر"), poll/reaction request, complaint, joke explanation without standalone humor, or plain insult/slur without a punchline.
- "news": news report, factoid, political/economic statement, or quote.
- "other": anything else that is not a joke.

Return STRICT JSON only in this exact schema:
{"results": [{"key": "<exact input key>", "is_joke": true, "category": "joke"}]}"""


def reconstruct_text(message: dict[str, Any]) -> str:
    """Reconstruct plain text from a Telegram message's text field."""
    raw = message.get("text", "")
    if isinstance(raw, list):
        return "".join(part if isinstance(part, str) else part.get("text", "") for part in raw)
    return str(raw) if raw is not None else ""


def is_media_or_poll(message: dict[str, Any]) -> bool:
    """Return True if the Telegram message carries media or a poll."""
    return "poll" in message or "photo" in message or "file" in message


def detect_channel_watermarks(messages: list[dict[str, Any]]) -> tuple[set[str], bool]:
    """Detect channel-owned @handles appearing at the tail of >=5% of messages."""
    tail_counts: collections.Counter[str] = collections.Counter()
    non_empty_count = 0

    for msg in messages:
        if msg.get("type") != "message":
            continue
        text = reconstruct_text(msg).strip()
        if not text:
            continue
        non_empty_count += 1
        mentions = [e for e in msg.get("text_entities", []) if e.get("type") == "mention"]
        if not mentions:
            continue
        last_mention = mentions[-1].get("text", "")
        if not last_mention:
            continue
        idx = text.rfind(last_mention)
        after = text[idx + len(last_mention) :]
        if not ALPHA_NUM_PERSIAN_RE.search(after):
            tail_counts[last_mention.lower()] += 1

    own_handles = {
        handle
        for handle, count in tail_counts.items()
        if non_empty_count > 0 and (count / non_empty_count) >= 0.05
    }

    text_only_msgs = [
        m for m in messages if m.get("type") == "message" and not is_media_or_poll(m)
    ]
    wm_hits = sum(
        1
        for m in text_only_msgs
        if any(
            e.get("type") == "mention" and e.get("text", "").lower() in own_handles
            for e in m.get("text_entities", [])
        )
    )
    channel_is_watermarked = (
        len(text_only_msgs) > 0 and (wm_hits / len(text_only_msgs)) >= 0.80
    )
    return own_handles, channel_is_watermarked


def clean_message_text(raw_text: str, own_handles: set[str]) -> tuple[str, str, str]:
    """Strip own watermarks and normalize text into (clean_text, core_text, dedup_key)."""
    clean_text = raw_text
    # Sort longest-first and enforce boundary so @diklofenak never truncates @diklofenak_jok.
    for handle in sorted(own_handles, key=len, reverse=True):
        clean_text = re.sub(
            rf"{re.escape(handle)}(?![A-Za-z0-9_])",
            "",
            clean_text,
            flags=re.IGNORECASE,
        )
    clean_text = clean_text.replace("\u200e", "").replace("\u200f", "").strip()

    core_text = CORE_STRIP_RE.sub("", clean_text)
    core_text = WHITESPACE_RE.sub(" ", core_text).strip()

    dedup_key = (
        core_text.replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ة", "ه")
        .lower()
    )
    return clean_text, core_text, dedup_key


def reaction_stats(message: dict[str, Any]) -> tuple[int, int, float]:
    """Compute (total_reactions, laugh_reactions, laugh_ratio) for a message."""
    reactions = message.get("reactions", [])
    total_rx = sum(r.get("count", 0) for r in reactions)
    laugh_rx = sum(
        r.get("count", 0) for r in reactions if r.get("emoji") in LAUGH_EMOJIS
    )
    laugh_ratio = (laugh_rx / total_rx) if total_rx > 0 else 0.0
    return total_rx, laugh_rx, laugh_ratio


def score_candidate(
    item: dict[str, Any],
    channel_is_watermarked: bool,
    low_rx_threshold: int,
) -> int:
    """Compute Stage 3 heuristic score for a normalized candidate message."""
    total_rx = item["total_reactions"]
    laugh_ratio = item["laugh_ratio"]
    clean_text = item["clean_text"]
    core_len = len(item["core_text"])

    score = 0
    if total_rx >= 5 and laugh_ratio >= 0.50:
        score += 2
    elif total_rx >= 5 and laugh_ratio >= 0.30:
        score += 1

    has_joke_pat = bool(CLASSIC_JOKE_PATTERN.search(clean_text))
    if has_joke_pat:
        score += 2

    if 50 <= core_len <= 800:
        score += 1

    if channel_is_watermarked and not item["has_own_handle"]:
        score -= 2

    if item["is_reply"]:
        score -= 2

    if total_rx < low_rx_threshold:
        score -= 1

    if core_len < 50 and not has_joke_pat:
        score -= 1

    if core_len > 1000:
        score -= 1

    return score


def process_channel_file(
    filepath: Path, seen_dedup_keys: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stages 1–3 on a single Telegram channel export file."""
    with filepath.open("r", encoding="utf-8") as f:
        data = json.load(f)

    source_file = filepath.name
    channel_name = data.get("name", source_file)
    messages = data.get("messages", [])
    own_handles, channel_is_watermarked = detect_channel_watermarks(messages)

    counts: collections.Counter[str] = collections.Counter()
    counts["total_raw"] = len(messages)

    rejected: list[dict[str, Any]] = []
    survivors: list[dict[str, Any]] = []

    def make_rejected(msg: dict[str, Any], reason: str, clean_text: str = "") -> dict[str, Any]:
        msg_id = msg.get("id")
        return {
            "key": f"{source_file}:{msg_id}",
            "id": msg_id,
            "source_file": source_file,
            "channel_name": channel_name,
            "reason": reason,
            "text": clean_text or reconstruct_text(msg).strip(),
        }

    # Stages 1 & 2
    for msg in messages:
        if msg.get("type") != "message":
            counts["drop_service_message"] += 1
            rejected.append(make_rejected(msg, "service_message"))
            continue

        if is_media_or_poll(msg):
            counts["drop_media_or_poll"] += 1
            rejected.append(make_rejected(msg, "media_or_poll"))
            continue

        entities = msg.get("text_entities", [])
        entity_types = {e.get("type") for e in entities}
        if entity_types & BLOCKED_ENTITIES:
            counts["drop_entity_link_or_contact"] += 1
            rejected.append(make_rejected(msg, "entity_link_or_contact"))
            continue

        mentions = [e.get("text", "").lower() for e in entities if e.get("type") == "mention"]
        if len(mentions) >= 2:
            counts["drop_multiple_mentions"] += 1
            rejected.append(make_rejected(msg, "multiple_mentions"))
            continue

        if any(m not in own_handles for m in mentions):
            counts["drop_external_mention"] += 1
            rejected.append(make_rejected(msg, "external_mention"))
            continue

        raw_text = reconstruct_text(msg)
        clean_text, core_text, dedup_key = clean_message_text(raw_text, own_handles)

        if AD_OR_META_PATTERN.search(clean_text):
            counts["drop_ad_or_meta_keyword"] += 1
            rejected.append(make_rejected(msg, "ad_or_meta_keyword", clean_text))
            continue

        if len(core_text) < 25 or len(core_text.split()) < 5:
            counts["drop_too_short"] += 1
            rejected.append(make_rejected(msg, "too_short", clean_text))
            continue

        if dedup_key in seen_dedup_keys:
            counts["drop_duplicate"] += 1
            rejected.append(make_rejected(msg, "duplicate", clean_text))
            continue
        seen_dedup_keys.add(dedup_key)

        total_rx, laugh_rx, laugh_ratio = reaction_stats(msg)
        survivors.append(
            {
                "key": f"{source_file}:{msg.get('id')}",
                "id": msg.get("id"),
                "date": msg.get("date"),
                "source_file": source_file,
                "channel_name": channel_name,
                "text": clean_text,
                "clean_text": clean_text,
                "core_text": core_text,
                "has_own_handle": any(m in own_handles for m in mentions),
                "is_reply": "reply_to_message_id" in msg,
                "is_forwarded": "forwarded_from" in msg,
                "total_reactions": total_rx,
                "laugh_reactions": laugh_rx,
                "laugh_ratio": round(laugh_ratio, 4),
            }
        )

    # Stage 3: per-channel p10 over surviving text-only messages
    rx_sorted = sorted(item["total_reactions"] for item in survivors)
    p10_rx = rx_sorted[int(len(rx_sorted) * 0.10)] if rx_sorted else 0
    low_rx_threshold = min(20, max(3, p10_rx))

    auto_accept: list[dict[str, Any]] = []
    gray_zone: list[dict[str, Any]] = []

    for item in survivors:
        score = score_candidate(item, channel_is_watermarked, low_rx_threshold)
        item["score"] = score
        item.pop("clean_text", None)
        item.pop("core_text", None)

        if score >= 3:
            counts["auto_accept"] += 1
            item["decision"] = "auto_accept"
            auto_accept.append(item)
        elif score <= -1:
            counts["auto_reject"] += 1
            rejected.append(
                {
                    "key": item["key"],
                    "id": item["id"],
                    "source_file": item["source_file"],
                    "channel_name": item["channel_name"],
                    "reason": "low_heuristic_score",
                    "score": score,
                    "text": item["text"],
                }
            )
        else:
            counts["gray_zone"] += 1
            gray_zone.append(item)

    file_stats = {
        "source_file": source_file,
        "channel_name": channel_name,
        "own_handles": sorted(own_handles),
        "channel_is_watermarked": channel_is_watermarked,
        "p10_rx_survivors": p10_rx,
        "low_rx_threshold": low_rx_threshold,
        "counts": dict(sorted(counts.items())),
    }
    return auto_accept, gray_zone, rejected, file_stats


def load_llm_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing llm_cache.jsonl, skipping any blank or corrupted lines."""
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError:
                print(f"[warn] Skipping corrupted line {line_num} in {cache_path}")
                continue
            key = entry.get("key")
            if isinstance(key, str) and isinstance(entry.get("is_joke"), bool):
                cache[key] = entry
    return cache


def strip_markdown_fences(raw: str) -> str:
    """Strip surrounding ```json ... ``` markdown code fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_llm_batch_response(
    raw_content: str, expected_keys: set[str]
) -> list[dict[str, Any]]:
    """Parse and validate JSON results from the LLM response."""
    cleaned = strip_markdown_fences(raw_content)
    # Extract outermost JSON object if model wrapped prose around it
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    payload = json.loads(cleaned)
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("LLM JSON missing 'results' list")

    parsed: list[dict[str, Any]] = []
    seen_in_resp: set[str] = set()
    for entry in results:
        if not isinstance(entry, dict):
            continue
        key = entry.get("key")
        is_joke = entry.get("is_joke")
        category = str(entry.get("category", "other")).lower().strip()
        if key not in expected_keys or key in seen_in_resp:
            continue
        if isinstance(is_joke, str):
            is_joke = is_joke.strip().lower() == "true"
        if not isinstance(is_joke, bool):
            continue
        if category not in VALID_CATEGORIES:
            category = "joke" if is_joke else "other"
        seen_in_resp.add(key)
        parsed.append({"key": key, "is_joke": is_joke, "category": category})

    if not parsed:
        raise ValueError("LLM returned no valid matching keys for batch")
    return parsed


def classify_batch_with_retry(
    client: Any,
    model: str,
    batch: list[dict[str, Any]],
    use_response_format: bool,
    max_retries: int = 3,
    stop_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Call chat completions with retry/backoff and automatic response_format fallback."""
    user_payload = [{"key": item["key"], "text": item["text"]} for item in batch]
    expected_keys = {item["key"] for item in batch}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Classify these Persian messages:\n"
            + json.dumps(user_payload, ensure_ascii=False),
        },
    ]

    backoff_seconds = [2, 4, 8]
    last_err: Exception | None = None

    for attempt in range(max_retries):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Stopped by user")
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0,
            }
            if use_response_format:
                kwargs["response_format"] = {"type": "json_object"}

            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception as api_err:
                if use_response_format and any(
                    tok in str(api_err).lower()
                    for tok in ("response_format", "json_object", "unsupported", "400")
                ):
                    print(
                        "[info] Proxy rejected response_format=json_object; "
                        "falling back to plain text JSON parsing."
                    )
                    use_response_format = False
                    kwargs.pop("response_format", None)
                    resp = client.chat.completions.create(**kwargs)
                else:
                    raise

            content = resp.choices[0].message.content or ""
            parsed = parse_llm_batch_response(content, expected_keys)
            return parsed, use_response_format
        except KeyboardInterrupt:
            raise
        except Exception as err:
            last_err = err
            if attempt < max_retries - 1:
                wait_s = backoff_seconds[attempt]
                print(
                    f"[warn] Batch attempt {attempt + 1}/{max_retries} failed "
                    f"({err}); retrying in {wait_s}s..."
                )
                if stop_event is not None:
                    if stop_event.wait(wait_s):
                        raise InterruptedError("Stopped by user")
                else:
                    time.sleep(wait_s)

    raise RuntimeError(f"Batch failed after {max_retries} attempts: {last_err}")


def run_llm_stage(
    gray_zone: list[dict[str, Any]],
    cache_path: Path,
    base_url: str,
    model: str,
    batch_size: int,
    timeout: float,
    max_llm_batches: int | None,
    workers: int = 1,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Run Stage 4 LLM classification concurrently with crash-safe resume support."""
    cache = load_llm_cache(cache_path)
    pending = [item for item in gray_zone if item["key"] not in cache]
    total_gray = len(gray_zone)
    already_cached = total_gray - len(pending)

    total_batches = (len(pending) + batch_size - 1) // batch_size
    if max_llm_batches is not None:
        total_batches = min(total_batches, max(0, max_llm_batches))

    print(
        f"[stage4] Gray zone: {total_gray} total, {already_cached} cached, "
        f"{len(pending)} pending (workers={workers})."
    )
    if not pending or total_batches == 0:
        return cache, False

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The 'openai' package is required for Stage 4. "
            "Install it or run with --skip-llm."
        ) from exc

    batches = [
        pending[i * batch_size : (i + 1) * batch_size] for i in range(total_batches)
    ]
    max_workers = max(1, min(workers, len(batches)))

    thread_local = threading.local()
    rf_lock = threading.Lock()
    rf_state = {"use_response_format": True}
    stop_event = threading.Event()
    interrupted = False

    def get_client() -> Any:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(base_url=base_url, api_key="not-needed", timeout=timeout)
            thread_local.client = client
        return client

    def worker_task(batch_idx: int, batch: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
        with rf_lock:
            use_rf = rf_state["use_response_format"]
        results, final_rf = classify_batch_with_retry(
            client=get_client(),
            model=model,
            batch=batch,
            use_response_format=use_rf,
            stop_event=stop_event,
        )
        if not final_rf:
            with rf_lock:
                rf_state["use_response_format"] = False
        return batch_idx, results

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    completed_batches = 0

    try:
        with cache_path.open("a", encoding="utf-8") as cache_file:
            future_to_batch = {
                executor.submit(worker_task, idx, batch): (idx, batch)
                for idx, batch in enumerate(batches)
            }
            try:
                for future in concurrent.futures.as_completed(future_to_batch):
                    batch_idx, batch = future_to_batch[future]
                    try:
                        _, results = future.result()
                    except Exception as err:
                        completed_batches += 1
                        print(
                            f"[error] Batch {batch_idx + 1}/{total_batches} failed: {err} "
                            f"(items remain pending for resume)"
                        )
                        continue

                    text_by_key = {item["key"]: item["text"] for item in batch}
                    for res in results:
                        record = {
                            "key": res["key"],
                            "is_joke": res["is_joke"],
                            "category": res["category"],
                            "model": model,
                            "text": text_by_key.get(res["key"], ""),
                        }
                        cache[res["key"]] = record
                        cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")

                    cache_file.flush()
                    os.fsync(cache_file.fileno())
                    completed_batches += 1

                    saved_now = sum(1 for item in gray_zone if item["key"] in cache)
                    print(
                        f"[stage4] Batch {completed_batches}/{total_batches} done "
                        f"(batch #{batch_idx + 1}, +{len(results)} items; "
                        f"{saved_now}/{total_gray} gray-zone cached)"
                    )
            except KeyboardInterrupt:
                interrupted = True
                stop_event.set()
                executor.shutdown(wait=False, cancel_futures=True)
                saved_now = sum(1 for item in gray_zone if item["key"] in cache)
                print(
                    f"\n[interrupted] Saved {saved_now}/{total_gray} gray-zone items "
                    f"to {cache_path}; re-run to resume."
                )
    finally:
        if not interrupted:
            executor.shutdown(wait=True)

    return cache, interrupted


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts as UTF-8 JSON Lines."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4-stage Persian Telegram joke extractor with LLM backup & resume."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("raw_data"),
        help="Directory containing Telegram JSON exports (default: raw_data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("extracted_jokes"),
        help="Output directory (default: extracted_jokes)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:20128/v1",
        help="OpenAI-compatible LLM endpoint URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openrouter",
        help="LLM model name (default: openrouter)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=15,
        help="Number of gray-zone messages per LLM request (default: 15)",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run Stages 1-3 only and write gray-zone items without calling LLM",
    )
    parser.add_argument(
        "--max-llm-batches",
        type=int,
        default=None,
        help="Optional cap on new LLM batches per run (useful for testing resume)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="OpenAI client request timeout in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent LLM worker threads (default: 1)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    return args


def main() -> int:
    args = parse_args()
    json_files = sorted(args.input_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files found in {args.input_dir}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "llm_cache.jsonl"

    seen_dedup_keys: set[str] = set()
    all_auto_accept: list[dict[str, Any]] = []
    all_gray_zone: list[dict[str, Any]] = []
    all_rejected: list[dict[str, Any]] = []
    per_file_stats: list[dict[str, Any]] = []

    for filepath in json_files:
        auto_acc, gray, rej, stats = process_channel_file(filepath, seen_dedup_keys)
        all_auto_accept.extend(auto_acc)
        all_gray_zone.extend(gray)
        all_rejected.extend(rej)
        per_file_stats.append(stats)
        print(
            f"[stages 1-3] {stats['source_file']}: "
            f"raw={stats['counts'].get('total_raw', 0)}, "
            f"auto_accept={len(auto_acc)}, gray_zone={len(gray)}, "
            f"rejected={len(rej)}, own_handles={stats['own_handles']}"
        )

    interrupted = False
    if args.skip_llm:
        cache = load_llm_cache(cache_path)
        print(
            f"[stage4] --skip-llm set; loaded {len(cache)} existing cached entries "
            f"from {cache_path}."
        )
    else:
        cache, interrupted = run_llm_stage(
            gray_zone=all_gray_zone,
            cache_path=cache_path,
            base_url=args.base_url,
            model=args.model,
            batch_size=args.batch_size,
            timeout=args.timeout,
            max_llm_batches=args.max_llm_batches,
            workers=args.workers,
        )

    llm_accept: list[dict[str, Any]] = []
    llm_reject: list[dict[str, Any]] = []
    gray_pending: list[dict[str, Any]] = []

    for item in all_gray_zone:
        cached = cache.get(item["key"])
        if cached is None:
            gray_pending.append(item)
            continue
        if cached["is_joke"]:
            accepted_item = dict(item)
            accepted_item["decision"] = "llm_accept"
            accepted_item["llm_category"] = cached.get("category", "joke")
            llm_accept.append(accepted_item)
        else:
            llm_reject.append(
                {
                    "key": item["key"],
                    "id": item["id"],
                    "source_file": item["source_file"],
                    "channel_name": item["channel_name"],
                    "reason": f"llm_{cached.get('category', 'not_joke')}",
                    "score": item.get("score"),
                    "text": item["text"],
                }
            )

    final_jokes = all_auto_accept + llm_accept
    final_rejected = all_rejected + llm_reject

    jokes_path = args.output_dir / "jokes.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"
    gray_path = args.output_dir / "gray_zone.jsonl"
    summary_path = args.output_dir / "summary.json"

    write_jsonl(jokes_path, final_jokes)
    write_jsonl(rejected_path, final_rejected)
    write_jsonl(gray_path, gray_pending)

    total_counts: collections.Counter[str] = collections.Counter()
    for fs in per_file_stats:
        for k, v in fs["counts"].items():
            total_counts[k] += v

    summary = {
        "files": per_file_stats,
        "totals": {
            **dict(sorted(total_counts.items())),
            "llm_accept": len(llm_accept),
            "llm_reject": len(llm_reject),
            "llm_pending": len(gray_pending),
            "final_jokes": len(final_jokes),
            "final_rejected": len(final_rejected),
            "interrupted": interrupted,
        },
        "outputs": {
            "jokes": str(jokes_path),
            "rejected": str(rejected_path),
            "gray_zone": str(gray_path),
            "llm_cache": str(cache_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"[done] final_jokes={len(final_jokes)} "
        f"(auto={len(all_auto_accept)}, llm={len(llm_accept)}), "
        f"rejected={len(final_rejected)}, llm_pending={len(gray_pending)}"
    )
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
