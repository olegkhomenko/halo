"""Score one checkpoint on the published test split. No network and no API key."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.eval_agent import Clock, ModelTurn, OfflineCompleter, run_episode  # noqa: E402
from halo_frugal.eval_score import score_dataset  # noqa: E402
from halo_frugal.generate import read_jsonl  # noqa: E402

Completer = Callable[[list[dict[str, str]], int], ModelTurn]
DEFAULT_ROWS = ROOT / "project" / "artifacts" / "dataset" / "test.jsonl"
DEFAULT_INDEX = ROOT / "project" / "artifacts" / "index" / "test"


def _endpoint(url: str) -> tuple[str, str]:
    parts = urlsplit(url.strip())
    return parts.scheme.lower(), parts.netloc.lower()


def writer_endpoint() -> str:
    return (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("WRITER_BASE_URL")
        or "https://api.tokenfactory.nebius.com/v1"
    )


def secondary_is_writer(endpoint: str) -> bool:
    return _endpoint(endpoint) == _endpoint(writer_endpoint())


def pages_from_index(index_dir: Path) -> dict[str, str]:
    documents = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
    return {item["url"]: item["markdown"] for item in documents}


def score_split(
    *,
    rows_path: Path,
    index_dir: Path,
    checkpoint: str,
    seed: int,
    completer: Completer,
    clock: Clock | None = None,
) -> dict[str, Any]:
    records = read_jsonl(rows_path)
    pages = pages_from_index(index_dir)
    outputs = {}
    for record in records:
        episode = run_episode(index_dir, record["question"], completer, seed=seed, clock=clock)
        outputs[record["id"]] = episode.as_output()
    return score_dataset(records, outputs, pages, seed=seed, checkpoint=checkpoint)


def main(
    argv: list[str] | None = None,
    *,
    completer: Completer | None = None,
    clock: Clock | None = None,
    report_dir: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Score a checkpoint on the published test split.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--rows", default=str(DEFAULT_ROWS))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--secondary-judge", default="", help="Off unless set. Refused when it is the writer endpoint.")
    args = parser.parse_args(argv)
    if args.split != "test":
        print("the eval command scores only the published test split", file=sys.stderr)
        return 1
    rows_path = Path(args.rows)
    records = read_jsonl(rows_path)
    if any(record.get("split") != "test" for record in records):
        print("the eval command scores only the published test split", file=sys.stderr)
        return 1
    if args.secondary_judge:
        if secondary_is_writer(args.secondary_judge):
            print("refusing the secondary judge because it points at the writer endpoint", file=sys.stderr)
            return 1
        print("refusing to open a socket for the secondary judge", file=sys.stderr)
        return 1
    index_dir = Path(args.index)
    if not (index_dir / "documents.json").is_file():
        print(f"missing index at {index_dir}", file=sys.stderr)
        return 1
    chosen = completer or OfflineCompleter()
    report = score_split(
        rows_path=rows_path,
        index_dir=index_dir,
        checkpoint=args.checkpoint,
        seed=args.seed,
        completer=chosen,
        clock=clock,
    )
    destination_dir = report_dir or (ROOT / "project" / "artifacts" / "eval")
    destination_dir.mkdir(parents=True, exist_ok=True)
    safe = args.checkpoint.replace("/", "__")
    path = destination_dir / f"{safe}-seed{args.seed}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "seed",
        "checkpoint",
        "exact_parameter",
        "multi_hop",
        "citation_precision",
        "abstention_accuracy",
        "total_tokens",
        "tool_calls",
        "wall_time_s",
        "quality_versus_cost",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
