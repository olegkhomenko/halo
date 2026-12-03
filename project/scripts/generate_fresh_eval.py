"""Collect one fresh documentation root and write split `fresh`. Matrix files stay unchanged."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import collect_fresh, fresh_slot, matrix_root_conflict  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    ChatCompletionsClient,
    generate_site,
    read_jsonl,
    write_jsonl,
)
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.sites import ARTIFACTS_ROOT, RAW_ROOT, Matrix, load_matrix  # noqa: E402
from halo_frugal.verify import omit_against_protected  # noqa: E402

FRESH_PROMPT_VERSION = "fresh-1"


def _protected(dataset_dir: Path) -> list[dict]:
    rows = []
    for name in ("train", "val", "test"):
        rows.extend(read_jsonl(dataset_dir / f"{name}.jsonl"))
    return rows


def _snapshot(dataset_dir: Path) -> dict[str, bytes | None]:
    found: dict[str, bytes | None] = {}
    for name in ("train", "val", "test"):
        path = dataset_dir / f"{name}.jsonl"
        found[name] = path.read_bytes() if path.is_file() else None
    return found


def main(
    argv: list[str] | None = None,
    *,
    client=None,
    writer: ChatCompletionsClient | None = None,
    raw_root: Path | None = None,
    artifacts_root: Path | None = None,
    matrix: Matrix | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Generate a fresh eval split outside the matrix.")
    parser.add_argument("--url", action="append", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.limit < 1:
        print("page limit must be at least 1", file=sys.stderr)
        return 1
    chosen_matrix = matrix or load_matrix()
    for url in args.url:
        conflict = matrix_root_conflict(url, chosen_matrix)
        if conflict:
            print(f"refusing matrix root {conflict}", file=sys.stderr)
            return 1
    if client is None:
        print("a Firecrawl client is required for a live fresh crawl", file=sys.stderr)
        return 1
    if writer is None:
        print("a writer client is required for fresh generation", file=sys.stderr)
        return 1
    source = raw_root or RAW_ROOT
    artifacts = artifacts_root or ARTIFACTS_ROOT
    dataset_dir = artifacts / "dataset"
    before = _snapshot(dataset_dir)
    for url in args.url:
        try:
            _manifest, pages = collect_fresh(
                url=url,
                limit=args.limit,
                matrix=chosen_matrix,
                raw_root=source,
                client=client,
            )
        except (RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        kept = [page for page in pages if page.kept]
        build_index(
            [{"url": page.url, "markdown": page.markdown} for page in kept],
            artifacts / "index" / "fresh",
        )
        host = urlsplit(url).netloc.lower()
        slot = fresh_slot(url, args.limit)
        records, notes = generate_site(
            slot=slot,
            pages=kept,
            quotas=chosen_matrix.pilot_quotas,
            seed=args.seed,
            client=writer,
            cache_dir=artifacts / "writer_cache",
            prompt_version=FRESH_PROMPT_VERSION,
        )
        expected = sum(chosen_matrix.pilot_quotas.values())
        if len(records) != expected:
            fresh_dir = artifacts / "fresh"
            fresh_dir.mkdir(parents=True, exist_ok=True)
            (fresh_dir / "shortfall.json").write_text(
                json.dumps({host: notes or [f"wrote {len(records)} of {expected}"]}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"{host} did not fill the fresh quota", file=sys.stderr)
            return 1
        kept_rows, omitted = omit_against_protected(records, _protected(dataset_dir))
        fresh_dir = artifacts / "fresh"
        write_jsonl(fresh_dir / f"{host}.jsonl", kept_rows)
        (fresh_dir / "omitted.json").write_text(json.dumps(omitted, indent=2) + "\n", encoding="utf-8")
    after = _snapshot(dataset_dir)
    if after != before:
        print("fresh generation rewrote a matrix split", file=sys.stderr)
        return 1
    print("wrote fresh rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
