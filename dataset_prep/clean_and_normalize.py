#!/usr/bin/env python3
"""Persian joke cleaning, Unicode normalization, and MinHash deduplication."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

# Arabic -> Persian character and digit normalization map.
CHAR_TRANSLATION = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ئ",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "أ": "ا",
        "إ": "ا",
        "آ": "آ",
        "ؤ": "و",
        "٠": "۰",
        "١": "۱",
        "٢": "۲",
        "٣": "۳",
        "٤": "۴",
        "٥": "۵",
        "٦": "۶",
        "٧": "۷",
        "٨": "۸",
        "٩": "۹",
    }
)

# Bidi controls and zero-width junk that never belong in clean Persian prose
# (excludes \u200c ZWNJ and \u200d ZWJ, which are handled carefully below).
BIDI_AND_JUNK_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Non-newline Unicode whitespace (e.g. NBSP \u00a0, thin space, etc.).
UNICODE_HSPACE_RE = re.compile(r"[^\S\r\n]+")

# Tatweel / kashida elongation.
KASHIDA_RE = re.compile(r"\u0640+")

# Zero-width padding runs (2+ ZWNJ/ZWJ in a row, e.g. "\u200c\u200c\u200c...").
# Note: valid emoji ZWJ sequences only ever use a single \u200d between codepoints.
ZW_RUN_RE = re.compile(r"[\u200c\u200d]{2,}")

# ZWNJ (\u200c) that sits next to whitespace, line start/end, or punctuation
# rather than joining two Persian letters inside a word.
PERSIAN_LETTER_CLASS = r"\u0621-\u065f\u067e\u0686\u0698\u06af\u06a9\u06cc\u064a\u0643"
STRAY_ZWNJ_RE = re.compile(
    rf"(?<![{PERSIAN_LETTER_CLASS}])\u200c|\u200c(?![{PERSIAN_LETTER_CLASS}])"
)

# Trailing signature-only line patterns:
# 1) Lines containing 🔞 with only emojis/spaces/punctuation (no Persian/Latin letters or digits)
ALPHA_NUM_ANY_RE = re.compile(r"[\u0600-\u06FFa-zA-Z0-9]")
TRAILING_META_HASHTAG_RE = re.compile(
    r"^(?:#(?:ارسالی|کوتاه_و_مختصر|فرهنگ_سازی|جوک|فان|طنز)\s*)+$"
)

# Dialogue / classic joke heuristics
DIALOGUE_CUES_RE = re.compile(
    r"(?:میگه|می‌گه|میگن|می‌گن|میپرسه|می‌پرسه|میپرسن|می‌پرسن|پرسید|گفت\s*:)"
)

# Conservative explicit/+18 lexical heuristic (combined with had_18_tag)
NSFW_LEXICON_RE = re.compile(
    r"(?:سکس|س\.کس|کیر|ک\.یر|کص|کوص|ممه|جق|ج-ق|کون(?:ی|ش|ت|ه|م)?|"
    r"مادرجنده|جنده|پستون|شرت|شورت|تخم(?:ام|اش|ت|ش)|حشری|ارضا|شیاف)"
)

# For fuzzy deduplication shingling
DEDUP_ALNUM_RE = re.compile(r"[^\u0600-\u06FFa-zA-Z0-9]")


def _strip_stray_zwj(text: str) -> str:
    """Remove \u200d (ZWJ) only when adjacent to whitespace or line boundaries.

    Preserves \u200d inside multi-codepoint emoji ZWJ sequences (e.g. 👨‍👩‍👧‍👦).
    """
    return re.sub(r"(?:^|(?<=\s))\u200d+|\u200d+(?=$|\s)", "", text)


def _is_trailing_signature_line(line: str) -> bool:
    """Return True if a trailing line is a Telegram channel signature or meta tag."""
    stripped = line.strip()
    if not stripped:
        return True
    if "🔞" in stripped and not ALPHA_NUM_ANY_RE.search(stripped):
        return True
    if TRAILING_META_HASHTAG_RE.match(stripped):
        return True
    return False


def clean_joke_text(raw_text: str) -> tuple[str, dict[str, Any]]:
    """Normalize Persian text and strip Telegram junk while keeping inline emojis.

    Returns ``(cleaned_text, metadata)``.
    """
    had_18_tag = "🔞" in raw_text

    # 1. NFKC converts Arabic Presentation Forms (\uFB50-\uFDFF, \uFE70-\uFEFF)
    #    into canonical Unicode characters.
    text = unicodedata.normalize("NFKC", raw_text)

    # 2. Map Arabic letters/digits to Persian equivalents.
    text = text.translate(CHAR_TRANSLATION)

    # 3. Normalize line endings and remove kashida + bidi/invisible junk.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = KASHIDA_RE.sub("", text)
    text = BIDI_AND_JUNK_RE.sub("", text)

    # 4. Strip zero-width padding runs (2+ ZWNJ/ZWJ), then stray ZWNJ/ZWJ.
    text = ZW_RUN_RE.sub("", text)
    text = STRAY_ZWNJ_RE.sub("", text)
    text = _strip_stray_zwj(text)

    # 5. Normalize horizontal spaces per line while preserving line breaks.
    lines = [UNICODE_HSPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]

    # 6. Pop trailing Telegram channel signature lines (e.g. "😂🔞", "#ارسالی").
    while lines and _is_trailing_signature_line(lines[-1]):
        lines.pop()

    # 7. Rejoin and collapse 3+ consecutive newlines to at most a single blank line.
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    char_len = len(cleaned)
    if char_len < 90:
        length_bucket = "short"
    elif char_len <= 250:
        length_bucket = "medium"
    else:
        length_bucket = "long"

    is_dialogue = bool(DIALOGUE_CUES_RE.search(cleaned)) or cleaned.count("\n") >= 2
    is_nsfw = had_18_tag or bool(NSFW_LEXICON_RE.search(cleaned))

    meta = {
        "had_18_tag": had_18_tag,
        "char_len": char_len,
        "length_bucket": length_bucket,
        "is_dialogue": is_dialogue,
        "is_nsfw_heuristic": is_nsfw,
    }
    return cleaned, meta


def _shingle_5grams(text: str) -> set[int]:
    """Compute hashed character 5-grams over stripped Persian/alphanumeric core."""
    core = DEDUP_ALNUM_RE.sub("", text).lower()
    if len(core) < 5:
        return {int.from_bytes(hashlib.blake2b(core.encode("utf-8"), digest_size=8).digest(), "little")}
    shingles: set[int] = set()
    for i in range(len(core) - 4):
        gram = core[i : i + 5].encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(gram, digest_size=8).digest(), "little")
        shingles.add(h)
    return shingles


def _minhash_signature(shingles: set[int], a: np.ndarray, b: np.ndarray, prime: int) -> np.ndarray:
    """Compute 64-permutation MinHash signature for a shingle set."""
    if not shingles:
        return np.zeros(len(a), dtype=np.uint64)
    arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))[:, None]
    # Use object/uint64 modular arithmetic safely under 2^61 - 1 prime.
    hashes = (arr * a[None, :] + b[None, :]) % prime
    return hashes.min(axis=0)


def deduplicate_jokes(
    records: list[dict[str, Any]],
    threshold: float = 0.80,
    num_perm: int = 64,
    bands: int = 16,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    """Remove near-duplicate jokes using MinHash LSH + exact 5-gram Jaccard check.

    Within each duplicate cluster, retains the record with the highest
    ``(laugh_reactions, score, len(text))``.
    Returns ``(deduped_records, num_removed)``.
    """
    n = len(records)
    if n <= 1:
        return list(records), 0

    rows_per_band = num_perm // bands
    prime = np.uint64((1 << 31) - 1)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(prime), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(prime), size=num_perm, dtype=np.uint64)

    shingle_sets: list[set[int]] = []
    buckets: dict[tuple[int, bytes], list[int]] = collections.defaultdict(list)

    for idx, rec in enumerate(records):
        shingles = _shingle_5grams(rec["text"])
        shingle_sets.append(shingles)
        sig = _minhash_signature(shingles, a, b, int(prime))
        for band_idx in range(bands):
            start = band_idx * rows_per_band
            band_bytes = sig[start : start + rows_per_band].tobytes()
            buckets[(band_idx, band_bytes)].append(idx)

    # Union-Find over verified near-duplicate pairs.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    checked_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Cap degenerate huge buckets just in case, though 5-gram LSH is sparse.
        if len(members) > 50:
            members = members[:50]
        for i_pos in range(len(members)):
            u = members[i_pos]
            su = shingle_sets[u]
            for j_pos in range(i_pos + 1, len(members)):
                v = members[j_pos]
                pair = (u, v) if u < v else (v, u)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                sv = shingle_sets[v]
                inter = len(su & sv)
                if inter == 0:
                    continue
                jaccard = inter / len(su | sv)
                if jaccard >= threshold:
                    union(u, v)

    clusters: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)

    kept_indices: list[int] = []
    for idxs in clusters.values():
        best_idx = max(
            idxs,
            key=lambda i: (
                records[i].get("laugh_reactions") or 0,
                records[i].get("score") or 0,
                len(records[i]["text"]),
            ),
        )
        kept_indices.append(best_idx)

    # Preserve original relative order for determinism.
    kept_indices.sort()
    deduped = [records[i] for i in kept_indices]
    return deduped, n - len(deduped)


def clean_and_deduplicate(
    raw_records: list[dict[str, Any]],
    min_chars: int = 25,
    max_chars: int = 1200,
    dedup_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Clean, length-filter, and near-deduplicate a list of extracted joke records."""
    cleaned_records: list[dict[str, Any]] = []
    dropped_too_short = 0
    dropped_too_long = 0
    dropped_empty = 0
    had_18_count = 0

    for rec in raw_records:
        raw_text = rec.get("text", "")
        cleaned_text, meta = clean_joke_text(raw_text)
        if not cleaned_text:
            dropped_empty += 1
            continue
        if len(cleaned_text) < min_chars:
            dropped_too_short += 1
            continue
        if len(cleaned_text) > max_chars:
            dropped_too_long += 1
            continue
        if meta["had_18_tag"]:
            had_18_count += 1

        new_rec = dict(rec)
        new_rec["text"] = cleaned_text
        new_rec.update(meta)
        cleaned_records.append(new_rec)

    deduped, dropped_near_dup = deduplicate_jokes(
        cleaned_records, threshold=dedup_threshold
    )

    stats = {
        "input_count": len(raw_records),
        "dropped_empty": dropped_empty,
        "dropped_too_short": dropped_too_short,
        "dropped_too_long": dropped_too_long,
        "after_length_filter": len(cleaned_records),
        "dropped_near_duplicate": dropped_near_dup,
        "final_count": len(deduped),
        "had_18_tag_count": had_18_count,
        "sources": dict(collections.Counter(r.get("source_file") for r in deduped)),
        "length_buckets": dict(collections.Counter(r.get("length_bucket") for r in deduped)),
        "nsfw_heuristic_count": sum(1 for r in deduped if r.get("is_nsfw_heuristic")),
    }
    return deduped, stats


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file into a list of dicts."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize Persian jokes, strip Telegram junk (keeping inline emojis), and deduplicate."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("extracted_jokes/jokes.jsonl"),
        help="Input JSONL path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("extracted_jokes/jokes_clean.jsonl"),
        help="Output cleaned JSONL path.",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Optional path to write cleaning statistics JSON.",
    )
    parser.add_argument("--min-chars", type=int, default=25)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--dedup-threshold", type=float, default=0.80)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run cleaning and print stats + quality checks without writing files.",
    )
    args = parser.parse_args()

    raw_records = load_jsonl(args.input)
    cleaned, stats = clean_and_deduplicate(
        raw_records,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        dedup_threshold=args.dedup_threshold,
    )

    # Sanity audit on cleaned output
    pres_forms = sum(1 for r in cleaned if re.search(r"[\uFB50-\uFDFF\uFE70-\uFEFF]", r["text"]))
    zw_runs = sum(1 for r in cleaned if re.search(r"[\u200c\u200d]{2,}", r["text"]))
    arabic_yk = sum(1 for r in cleaned if ("ي" in r["text"] or "ك" in r["text"]))
    has_emoji = sum(
        1 for r in cleaned if re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", r["text"])
    )
    has_18 = sum(1 for r in cleaned if "🔞" in r["text"])

    stats["audit"] = {
        "remaining_arabic_presentation_forms": pres_forms,
        "remaining_zw_runs_ge2": zw_runs,
        "remaining_arabic_ye_ke": arabic_yk,
        "records_with_inline_emojis": has_emoji,
        "remaining_18_emoji": has_18,
    }

    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if not args.dry_run:
        save_jsonl(args.output, cleaned)
        print(f"Wrote {len(cleaned)} cleaned jokes to {args.output}")
        if args.stats_output:
            args.stats_output.parent.mkdir(parents=True, exist_ok=True)
            args.stats_output.write_text(
                json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
