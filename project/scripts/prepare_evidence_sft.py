"""Replay frozen training questions into evidence-grounded SFT conversations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.checkpoint_completer import TOOLS, resolve_template_messages  # noqa: E402
from halo_frugal.eval_agent import MAX_SEARCH_HITS, PASSAGE_CHARS, ModelTurn, ToolCall, run_episode  # noqa: E402
from halo_frugal.eval_score import abstention_hit  # noqa: E402
from halo_frugal.finalize import BASE_MODEL, PROTECTED, Record  # noqa: E402
from halo_frugal.generate import read_jsonl  # noqa: E402
from halo_frugal.index_store import open_page, search_docs  # noqa: E402


class UnreachableEvidence(ValueError):
    """The demonstration would require evidence outside the available tool responses."""


def _search_clauses(question: str) -> list[str]:
    """Derive focused sub-queries from a compound question without peeking at gold URLs."""
    parts = [part.strip(" ?!.,;:") for part in re.split(r"\band\b|\bversus\b|[,;?]", question)]
    return [part for part in parts if len(part.split()) >= 3 and part != question.strip(" ?!.,;:")]


def _choose_followup_query(index: Path, question: str, missing_urls: set[str]) -> str | None:
    """Return the first question clause whose top search hits cover all missing URLs."""
    for clause in _search_clauses(question):
        found = {hit["url"] for hit in search_docs(index, clause, k=MAX_SEARCH_HITS)}
        if missing_urls <= found:
            return clause
    return None


def _passage_offset(page_text: str, quote: str, default_start: int, default_end: int) -> int | None:
    """Pick a clean offset covering `quote`, preferring natural chunk boundaries."""
    pos = page_text.find(quote)
    if pos < 0 or len(quote) > PASSAGE_CHARS:
        return None
    quote_end = pos + len(quote)
    candidates = [
        0,
        default_end,
        max(0, default_start - PASSAGE_CHARS),
        (pos // 1000) * 1000,
        max(0, pos - 100),
    ]
    for offset in candidates:
        end = min(offset + PASSAGE_CHARS, len(page_text))
        if offset <= pos and quote_end <= end:
            return offset
    return None


def _site_matches_url(site: str | None, url: str) -> bool:
    """Check whether a search hit belongs to the question's documentation site."""
    if not site:
        return False
    tokens = [token for token in re.split(r"[^a-z0-9]+", site.lower()) if len(token) >= 2]
    lowered = url.lower()
    return any(token in lowered for token in tokens)


def _final_answer(record: Record, urls: list[str], *, verbatim_evidence: bool) -> str:
    """Format the final grounded answer, optionally adding verbatim excerpts for multi-hop/troubleshooting."""
    base_answer = str(record["answer"]).strip()
    if verbatim_evidence and record.get("question_type") in ("multi_hop", "troubleshooting"):
        facts = [str(fact) for fact in (record.get("required_facts") or []) if fact]
        missing = [fact for fact in facts if fact not in base_answer]
        if missing:
            quotes = []
            seen_quotes: set[str] = set()
            for item in record.get("gold_quotes") or []:
                quote = str(item.get("quote") or "").strip()
                if not quote or quote in seen_quotes:
                    continue
                if any(fact in quote for fact in missing):
                    seen_quotes.add(quote)
                    quotes.append(quote)
            if quotes:
                evidence_lines = "\n".join(f"- {quote}" for quote in quotes)
                return f"{base_answer}\nEvidence:\n{evidence_lines}\nSources: {' '.join(urls)}"
    return f"{base_answer}\nSources: {' '.join(urls)}"


def build_trace(
    record: Record,
    index: Path,
    *,
    verbatim_evidence: bool = False,
    pivot_recovery: bool = False,
) -> Record:
    """Return a demonstration whose explicit citations were shown by the tools."""
    if record["split"] != "train":
        raise ValueError("evidence SFT accepts only training questions")
    question = record["question"]
    gold = record["gold_quotes"]
    urls = list(dict.fromkeys(item["url"] for item in gold))
    transcript: list[dict[str, str]] = []
    turn = 0
    found_urls: set[str] = set()
    opened_urls: set[str] = set()
    opened_passages: list[dict[str, object]] = []
    pending_missing_urls: list[str] = []
    pending_pivot_url: str | None = None

    def _collect_observations(messages: list[dict[str, str]]) -> None:
        nonlocal opened_passages
        opened_passages = []
        for message in messages:
            if message.get("role") != "tool":
                continue
            try:
                payload = json.loads(message["content"])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "length" in payload and "url" in payload:
                opened_passages.append(payload)

    def _offset_calls_for_missing_quotes() -> list[ToolCall]:
        calls: list[ToolCall] = []
        seen: set[tuple[str, int]] = set()
        for quote in gold:
            url = quote["url"]
            if url not in opened_urls:
                continue
            if any(p["url"] == url and quote["quote"] in str(p["text"]) for p in opened_passages):
                continue
            page_text = open_page(index, url)
            last_passage = next((p for p in reversed(opened_passages) if p["url"] == url), None)
            default_start = int(last_passage["start"]) if last_passage else 0
            default_end = int(last_passage["end"]) if last_passage else PASSAGE_CHARS
            offset = _passage_offset(page_text, quote["quote"], default_start, default_end)
            if offset is None:
                raise UnreachableEvidence("source_passage_missing_quote")
            key = (url, offset)
            if key not in seen:
                seen.add(key)
                calls.append(ToolCall("open_page", {"url": url, "offset": offset}, True, ""))
        return calls

    def demonstrate(messages: list[dict[str, str]], seed: int) -> ModelTurn:
        nonlocal transcript, turn, found_urls, pending_missing_urls, pending_pivot_url
        turn += 1
        transcript = list(messages)
        if turn == 1:
            return ModelTurn("", [ToolCall("search_docs", {"query": question, "k": MAX_SEARCH_HITS}, True, "")])
        if not record["is_answerable"]:
            answer = "The supplied documentation does not contain that information."
            if not abstention_hit(record, answer):
                raise ValueError(f"invalid abstention question {record['id']}")
            if turn == 2:
                hits = json.loads(messages[-1]["content"])
                if hits and _site_matches_url(record.get("site"), hits[0]["url"]):
                    return ModelTurn("", [ToolCall("open_page", {"url": hits[0]["url"]}, True, "")])
            return ModelTurn(answer)
        if turn == 2:
            if not urls:
                raise UnreachableEvidence("source_not_in_search")
            hits = json.loads(messages[-1]["content"])
            found_urls = {hit["url"] for hit in hits}
            missing = [url for url in urls if url not in found_urls]
            if (
                pivot_recovery
                and not missing
                and len(urls) == 1
                and hits
                and hits[0]["url"] != urls[0]
                and int(str(record["id"])[:2], 16) % 4 == 0
            ):
                gold_text = open_page(index, urls[0])
                from halo_frugal.eval_agent import page_passage  # noqa: PLC0415

                default_view = page_passage(urls[0], gold_text, question, None)["text"]
                if all(item["quote"] in default_view for item in gold):
                    pending_pivot_url = urls[0]
                    opened_urls.add(hits[0]["url"])
                    return ModelTurn("", [ToolCall("open_page", {"url": hits[0]["url"]}, True, "")])
            calls: list[ToolCall] = []
            for url in urls:
                if url in found_urls:
                    calls.append(ToolCall("open_page", {"url": url}, True, ""))
                    opened_urls.add(url)
            if missing:
                followup = _choose_followup_query(index, question, set(missing))
                if followup is None:
                    raise UnreachableEvidence("source_not_in_search")
                pending_missing_urls = missing
                calls.append(ToolCall("search_docs", {"query": followup, "k": MAX_SEARCH_HITS}, True, ""))
            return ModelTurn("", calls)
        if turn == 3:
            _collect_observations(messages)
            calls = []
            if pending_pivot_url is not None:
                calls.append(ToolCall("open_page", {"url": pending_pivot_url}, True, ""))
                opened_urls.add(pending_pivot_url)
                pending_pivot_url = None
                return ModelTurn("", calls)
            if pending_missing_urls:
                for url in pending_missing_urls:
                    calls.append(ToolCall("open_page", {"url": url}, True, ""))
                    opened_urls.add(url)
                pending_missing_urls = []
            calls.extend(_offset_calls_for_missing_quotes())
            if calls:
                return ModelTurn("", calls)
        return ModelTurn(_final_answer(record, urls, verbatim_evidence=verbatim_evidence))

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
