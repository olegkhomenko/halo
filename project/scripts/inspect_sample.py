"""Write the seeded inspection report for the published training split."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.generate import read_jsonl  # noqa: E402
from halo_frugal.verify import RecordCheckError, verify_record  # noqa: E402


def _pages_from_index(index_dir: Path) -> dict[str, str]:
    path = index_dir / "documents.json"
    if not path.is_file():
        return {}
    documents = json.loads(path.read_text(encoding="utf-8"))
    return {item["url"]: item["markdown"] for item in documents}


def _pages_from_raw(raw_root: Path) -> dict[str, str]:
    pages: dict[str, str] = {}
    if not raw_root.is_dir():
        return pages
    for path in raw_root.rglob("pages.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("pages", []):
            if item.get("kept") and item.get("url"):
                pages[item["url"]] = item.get("markdown") or ""
    return pages


def quote_result(record: dict[str, Any], pages_by_url: dict[str, str]) -> str:
    try:
        verify_record(record, pages_by_url)
    except RecordCheckError as exc:
        return f"fail: {exc}"
    return "pass"


def render_report(
    records: list[dict[str, Any]],
    pages_by_url: dict[str, str],
    *,
    seed: int,
    sample_size: int,
) -> tuple[str, bool]:
    if not records:
        text = (
            f"# Inspection report\n\nSeed: {seed}\n\n"
            "The published train split is empty.\n"
        )
        return text, True
    ordered = sorted(records, key=lambda record: record["id"])
    failures = [quote_result(record, pages_by_url) for record in ordered]
    failed = [
        (record, result)
        for record, result in zip(ordered, failures)
        if result != "pass"
    ]
    rng = random.Random(seed)
    count = min(sample_size, len(ordered))
    sampled = rng.sample(ordered, count) if count < len(ordered) else list(ordered)
    lines = [
        "# Inspection report",
        "",
        f"Seed: {seed}",
        f"Train rows: {len(ordered)}",
        f"Sampled: {len(sampled)}",
        "",
    ]
    if failed:
        lines.append("## Failures")
        lines.append("")
        for record, result in failed:
            lines.append(f"- {record['id']}: {result}")
        lines.append("")
    for record in sampled:
        result = quote_result(record, pages_by_url)
        lines.extend(
            [
                f"## {record['id']}",
                "",
                f"- site: {record['site']}",
                f"- type: {record['question_type']}",
                f"- is_answerable: {record['is_answerable']}",
                f"- question: {record['question']}",
                f"- answer: {record['answer']}",
                f"- addresses: {', '.join(record['gold_urls'])}",
                f"- quote check: {result}",
                "",
                "### gold_quotes",
                "",
            ]
        )
        if not record["gold_quotes"]:
            lines.append("- none")
            lines.append("")
        for entry in record["gold_quotes"]:
            lines.append(f"- url: {entry['url']}")
            lines.append(f"  quote: {entry['quote']}")
        lines.append("")
    return "\n".join(lines), not failed


def main(
    argv: list[str] | None = None,
    *,
    rows_path: Path | None = None,
    report_dir: Path | None = None,
    pages_by_url: dict[str, str] | None = None,
    raw_root: Path | None = None,
    index_dir: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Sample training rows and record the quote check.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args(argv)
    source = rows_path or (ROOT / "project" / "artifacts" / "dataset" / "train.jsonl")
    records = read_jsonl(source)
    pages = dict(pages_by_url or {})
    if not pages:
        pages.update(_pages_from_index(index_dir or (ROOT / "project" / "artifacts" / "index" / "train")))
        pages.update(_pages_from_raw(raw_root or (ROOT / "project" / "raw_crawl")))
    text, ok = render_report(records, pages, seed=args.seed, sample_size=args.n)
    destination_dir = report_dir or (ROOT / "project" / "artifacts" / "reports")
    destination_dir.mkdir(parents=True, exist_ok=True)
    path = destination_dir / f"inspect-{args.seed}.md"
    path.write_text(text, encoding="utf-8")
    print(path)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
