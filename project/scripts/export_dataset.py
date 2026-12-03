"""Upload the published splits to a private Hub repo after the gates pass."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.export_hub import export_dataset  # noqa: E402
from halo_frugal.generate import read_jsonl  # noqa: E402
from halo_frugal.sites import ARTIFACTS_ROOT  # noqa: E402

Uploader = Callable[..., None]


def _pages(artifacts: Path) -> dict[str, str]:
    pages: dict[str, str] = {}
    index_root = artifacts / "index"
    if not index_root.is_dir():
        return pages
    for path in index_root.glob("*/documents.json"):
        for item in json.loads(path.read_text(encoding="utf-8")):
            pages[item["url"]] = item["markdown"]
    return pages


def main(
    argv: list[str] | None = None,
    *,
    artifacts_root: Path | None = None,
    records_by_split: dict[str, list[dict[str, Any]]] | None = None,
    pages_by_url: dict[str, str] | None = None,
    file_texts: dict[str, str] | None = None,
    uploader: Uploader | None = None,
    token: str | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Export published splits after the dataset gates.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args(argv)
    artifacts = artifacts_root or ARTIFACTS_ROOT
    dataset_dir = artifacts / "dataset"
    loaded = records_by_split
    texts = file_texts
    if loaded is None:
        loaded = {}
        texts = {}
        for split in ("train", "val", "test"):
            path = dataset_dir / f"{split}.jsonl"
            rows = read_jsonl(path)
            loaded[split] = rows
            if path.is_file():
                texts[f"{split}.jsonl"] = path.read_text(encoding="utf-8")
    if texts is None:
        texts = {}
    pages = pages_by_url if pages_by_url is not None else _pages(artifacts)
    hf_token = token if token is not None else os.environ.get("HF_TOKEN", "")
    if not hf_token and uploader is None:
        print("HF_TOKEN is required for export", file=sys.stderr)
        return 1
    code, message = export_dataset(
        records_by_split=loaded,
        pages_by_url=pages,
        repo=args.repo,
        token=hf_token,
        public=args.public,
        artifacts_root=artifacts,
        file_texts=texts,
        uploader=uploader,
    )
    print(message, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
