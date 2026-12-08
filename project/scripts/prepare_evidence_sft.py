"""Replay frozen training questions into evidence-grounded SFT conversations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.checkpoint_completer import TOOLS, resolve_template_messages  # noqa: E402
from halo_frugal.eval_agent import MAX_SEARCH_HITS, ModelTurn, ToolCall, run_episode  # noqa: E402
from halo_frugal.eval_score import abstention_hit  # noqa: E402
from halo_frugal.finalize import BASE_MODEL, PROTECTED, Record  # noqa: E402
from halo_frugal.generate import read_jsonl  # noqa: E402


class UnreachableEvidence(ValueError):
    """The demonstration would require evidence outside the available tool responses."""


def build_trace(record: Record, index: Path) -> Record:
    """Return a demonstration whose explicit citations were shown by the tools."""
    if record["split"] != "train":
        raise ValueError("evidence SFT accepts only training questions")
    question = record["question"]
    gold = record["gold_quotes"]
    urls = list(dict.fromkeys(item["url"] for item in gold))
    calls = [ToolCall("open_page", {"url": url}, True, "") for url in urls]
    transcript: list[dict[str, str]] = []
    turn = 0

    def demonstrate(messages: list[dict[str, str]], seed: int) -> ModelTurn:
        nonlocal transcript, turn
        turn += 1
        transcript = list(messages)
        if turn == 1:
            return ModelTurn("", [ToolCall("search_docs", {"query": question, "k": MAX_SEARCH_HITS}, True, "")])
        if not record["is_answerable"]:
            answer = "The supplied documentation does not contain that information."
            if not abstention_hit(record, answer):
                raise ValueError(f"invalid abstention question {record['id']}")
            return ModelTurn(answer)
        if turn == 2:
            found = {hit["url"] for hit in json.loads(messages[-1]["content"])}
            if not urls or not set(urls) <= found:
                raise UnreachableEvidence("source_not_in_search")
            return ModelTurn("", calls[:1])
        if turn == 3 and len(calls) > 1:
            return ModelTurn("", calls[1:])
        return ModelTurn(f"{record['answer']}\nSources: {' '.join(urls)}")

    episode = run_episode(index, question, demonstrate, seed=0)
    if episode.budget_outcome != "answered" or episode.malformed_calls:
        raise ValueError(f"invalid tool replay for {record['id']}")
    opened = [passage for passage in episode.observations if "length" in passage]
    for quote in gold:
        if not any(quote["url"] == page["url"] and quote["quote"] in page["text"] for page in opened):
            raise UnreachableEvidence("source_passage_missing_quote")
    transcript.append({"role": "assistant", "content": episode.answer})
    return {"id": record["id"], "messages": resolve_template_messages(transcript), "tools": TOOLS}


def load_training_inputs(manifest_path: Path) -> tuple[list[Record], Path]:
    """Verify only the protected training questions and the sealed training index."""
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("profile") != "finalization" or manifest.get("base_model") != BASE_MODEL:
        raise ValueError("use the finalized release for the pinned Qwen base")
    root = manifest_path.parent
    files = manifest["files"]
    names = ("train.jsonl", *(f"index/train/{name}.json" for name in ("documents", "bm25", "hybrid")))
    if files.get("train.jsonl") != PROTECTED["dataset/train.jsonl"]:
        raise ValueError("training questions differ from the protected split")
    for name in names:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != files.get(name):
            raise ValueError(f"training input digest mismatch for {name}")
    rows = read_jsonl(root / "train.jsonl")
    if len(rows) != manifest["splits"]["train"]["rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("training rows disagree with the finalized release")
    return rows, root / "index/train"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="sealed release manifest")
    parser.add_argument("--output", type=Path, required=True, help="new conversation JSONL file")
    args = parser.parse_args(argv)
    try:
        rows, index = load_training_inputs(args.release)
        included: Counter[str] = Counter()
        excluded: Counter[str] = Counter()
        traces = []
        for row in rows:
            try:
                traces.append(build_trace(row, index))
            except UnreachableEvidence as exc:
                excluded[str(exc)] += 1
            else:
                included[row["question_type"]] += 1
        if set(included) != {row["question_type"] for row in rows}:
            raise ValueError("at least one training question type has no usable demonstration")
        payload = "".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in traces).encode("utf-8")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as handle:
            handle.write(payload)
    except (KeyError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps({"conversations": len(traces), "included": included, "excluded": excluded,
                      "sha256": hashlib.sha256(payload).hexdigest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
