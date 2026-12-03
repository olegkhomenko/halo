"""Write the SFT warm-up conversations from the train split and the local index.

The assistant turns use the same search_docs and open_page JSON the environment
reads. An answerable row opens its first gold page. An unanswerable row searches
and then gives the gold abstention. This command does not open a socket.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.grpo_env import SYSTEM_PROMPT  # noqa: E402
from halo_frugal.index_store import PageNotFoundError, open_page, search_docs  # noqa: E402

DEFAULT_ROWS = ROOT / "project" / "artifacts" / "dataset" / "train.jsonl"
DEFAULT_INDEX = ROOT / "project" / "artifacts" / "index" / "train"
DEFAULT_OUTPUT = ROOT / "project" / "artifacts" / "dataset" / "sft_warmup.jsonl"
OBSERVATION_CHARS = 2000

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the local documentation index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "k": {"type": "integer", "description": "How many hits to return"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_page",
            "description": "Open one documentation page by url.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Page url"}},
                "required": ["url"],
            },
        },
    },
]


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def warmup_messages(record: dict, index_dir: Path) -> list[dict]:
    question = str(record["question"])
    query = " ".join(question.split())[:240]
    hits = search_docs(index_dir, query, k=3)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("call_search", "search_docs", {"query": query, "k": 3})],
        },
        {"role": "tool", "tool_call_id": "call_search", "content": json.dumps(hits)[:OBSERVATION_CHARS]},
    ]
    if record.get("is_answerable") and record.get("gold_urls"):
        url = record["gold_urls"][0]
        try:
            page = open_page(index_dir, url)[:OBSERVATION_CHARS]
        except PageNotFoundError as exc:
            page = str(exc)
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_call("call_open", "open_page", {"url": url})],
                },
                {"role": "tool", "tool_call_id": "call_open", "content": page},
            ]
        )
    messages.append({"role": "assistant", "content": str(record.get("answer") or "")})
    return messages


def write_warmup(rows: list[dict], index_dir: Path, destination: Path) -> int:
    if not (index_dir / "documents.json").is_file():
        raise FileNotFoundError(f"index documents.json is missing under {index_dir}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for record in rows:
        lines.append(
            json.dumps({"messages": warmup_messages(record, index_dir), "tools": TOOLS}, ensure_ascii=False)
        )
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the SFT warm-up conversation file.")
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.rows.is_file():
        print(f"missing train rows at {args.rows}", file=sys.stderr)
        return 1
    try:
        count = write_warmup(read_jsonl(args.rows), args.index, args.output)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"wrote {count} conversations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
