#!/usr/bin/env python3
"""Upload raw extracted Persian jokes to a Hugging Face dataset repository."""

from __future__ import annotations

import argparse
import collections
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def build_dataset_card(repo_id: str, total_rows: int, sources: dict[str, int]) -> str:
    """Generate a Hugging Face dataset card README.md with YAML metadata."""
    source_lines = "\n".join(f"- `{src}`: {cnt:,} jokes" for src, cnt in sorted(sources.items()))
    return f"""---
language:
- fa
task_categories:
- text-generation
tags:
- persian
- jokes
- telegram
- raw
configs:
- config_name: default
  data_files:
  - split: train
    path: data/jokes.jsonl
---

# {repo_id}

Raw extracted Persian jokes from Telegram humor channels (pre-normalization backup before SFT prompt generation).

## Summary

- **Total rows**: {total_rows:,}
- **Sources**:
{source_lines}

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", split="train")
print(ds[0])
```
"""


def inspect_jsonl(input_path: Path) -> tuple[int, dict[str, int]]:
    """Validate JSONL rows and return total count + per-source breakdown."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    sources: collections.Counter[str] = collections.Counter()
    total = 0
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_no}: {exc}") from exc
            if "text" not in obj:
                raise ValueError(f"Missing 'text' field at {input_path}:{line_no}")
            total += 1
            sources[str(obj.get("source_file", "unknown"))] += 1
    return total, dict(sources)


def upload_to_hub(
    input_path: Path,
    repo_id: str,
    summary_path: Path | None = None,
    private: bool = False,
    token: str | None = None,
    dry_run: bool = False,
) -> None:
    """Validate and upload the extracted jokes JSONL to Hugging Face Hub."""
    total_rows, sources = inspect_jsonl(input_path)
    print(f"Validated {total_rows:,} rows from {input_path}")
    print(f"Sources: {json.dumps(sources, ensure_ascii=False)}")

    if dry_run:
        print(f"[DRY RUN] Would create/update HF dataset repo '{repo_id}' (private={private})")
        print(f"[DRY RUN] Would upload {input_path} -> data/jokes.jsonl")
        if summary_path and summary_path.exists():
            print(f"[DRY RUN] Would upload {summary_path} -> summary.json")
        return

    from huggingface_hub import HfApi  # Lazy import for local dry-runs without HF installed

    resolved_token = token or os.environ.get("HF_TOKEN")
    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    api.upload_file(
        path_or_fileobj=str(input_path),
        path_in_repo="data/jokes.jsonl",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload extracted raw Persian jokes JSONL",
    )
    print(f"Uploaded {input_path} -> {repo_id}/data/jokes.jsonl")

    if summary_path and summary_path.exists():
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="summary.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload extraction summary.json",
        )
        print(f"Uploaded {summary_path} -> {repo_id}/summary.json")

    card_text = build_dataset_card(repo_id, total_rows, sources)
    with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tmp:
        tmp.write(card_text)
        tmp_path = Path(tmp.name)

    try:
        api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Update dataset card",
        )
        print(f"Uploaded dataset card -> {repo_id}/README.md")
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"Done! Dataset available at: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload extracted Persian jokes JSONL to Hugging Face Hub."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("extracted_jokes/jokes.jsonl"),
        help="Path to extracted jokes JSONL.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("extracted_jokes/summary.json"),
        help="Optional path to extraction summary JSON.",
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face dataset repo ID (e.g. username/persian-jokes-raw).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the dataset repository as private.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face API token (defaults to HF_TOKEN env var or cached login).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print upload plan without contacting Hugging Face.",
    )
    args = parser.parse_args()

    upload_to_hub(
        input_path=args.input,
        repo_id=args.repo_id,
        summary_path=args.summary,
        private=args.private,
        token=args.token,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
