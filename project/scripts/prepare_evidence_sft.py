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


_STOPWORDS = frozenset(
    {
        "what", "which", "when", "where", "how", "does", "do", "is", "are", "was", "were",
        "the", "a", "an", "in", "on", "of", "to", "for", "with", "by", "from", "at", "as",
        "that", "this", "these", "those", "be", "can", "will", "should", "must", "and", "or",
        "not", "if", "it", "its", "you", "your", "their", "they", "use", "using", "used",
        "set", "get", "make", "need", "needs", "causes", "cause", "happen", "happens",
        "between", "into", "about", "after", "before", "during", "without", "within", "than",
    }
)


def _extract_keyword_queries(question: str, site: str | None) -> list[str]:
    """Derive concise technical keyword queries purely from `question` and `site`."""
    candidates: list[str] = []
    # 1. Backticked and quoted technical terms
    specials = re.findall(r"`([^`]+)`|\"([^\"]+)\"", question)
    tech_terms = [a or b for a, b in specials if (a or b).strip()]
    # 2. CLI flags, dotted identifiers, snake_case, CamelCase, kebab-case
    for tok in re.findall(r"--[a-zA-Z0-9_-]+|[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_.-]+|[a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-z]{2,}-[a-z0-9-]{2,}", question):
        if tok not in tech_terms:
            tech_terms.append(tok)
    site_prefix = f"{site.replace('-', ' ')} " if site else ""
    if tech_terms:
        joined = " ".join(tech_terms[:4])
        candidates.append(joined)
        if site_prefix:
            candidates.append(f"{site_prefix}{joined}")
        for term in tech_terms[:4]:
            if len(term) >= 3:
                candidates.append(f"{site_prefix}{term}".strip())
                candidates.append(term)
    # 3. Broader clause splits (or / when / after / before / while / if / vs)
    for part in re.split(r"\bor\b|\bwhen\b|\bafter\b|\bbefore\b|\bwhile\b|\bif\b|\bvs\.?\b", question, flags=re.IGNORECASE):
        cleaned = part.strip(" ?!.,;:")
        if len(cleaned.split()) >= 3 and cleaned != question.strip(" ?!.,;:"):
            candidates.append(cleaned)
            if site_prefix and site.lower() not in cleaned.lower():
                candidates.append(f"{site_prefix}{cleaned}")
    # 4. Content keywords (non-stopword tokens) & sliding 4-word windows
    words = [w for w in re.findall(r"[A-Za-z0-9_.:/-]+", question) if len(w) >= 3 and w.lower() not in _STOPWORDS]
    if len(words) >= 2:
        candidates.append(f"{site_prefix}{' '.join(words[:6])}".strip())
        candidates.append(" ".join(words[:5]))
        if len(words) > 5:
            candidates.append(f"{site_prefix}{' '.join(words[-5:])}".strip())
            candidates.append(" ".join(words[-5:]))
        for i in range(0, max(0, len(words) - 3), 2):
            win = " ".join(words[i : i + 4])
            candidates.append(f"{site_prefix}{win}".strip())
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    q_norm = question.strip(" ?!.,;:").lower()
    for c in candidates:
        c = re.sub(r"\s+", " ", c).strip()
        if not c or c.lower() == q_norm or c.lower() in seen:
            continue
        seen.add(c.lower())
        out.append(c)
    return out


def _search_clauses(question: str, *, site: str | None = None, keyword_reformulation: bool = False) -> list[str]:
    """Derive focused sub-queries from a compound question without peeking at gold URLs."""
    parts = [part.strip(" ?!.,;:") for part in re.split(r"\band\b|\bversus\b|[,;?]", question)]
    clauses = [part for part in parts if len(part.split()) >= 3 and part != question.strip(" ?!.,;:")]
    if not keyword_reformulation:
        return clauses
    seen = {c.lower() for c in clauses}
    for extra in _extract_keyword_queries(question, site):
        if extra.lower() not in seen:
            seen.add(extra.lower())
            clauses.append(extra)
    return clauses


def _choose_followup_query(
    index: Path,
    question: str,
    missing_urls: set[str],
    *,
    site: str | None = None,
    keyword_reformulation: bool = False,
) -> str | None:
    """Return the first question clause whose top search hits cover all missing URLs."""
    for clause in _search_clauses(question, site=site, keyword_reformulation=keyword_reformulation):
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
    keyword_reformulation: bool = False,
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
                site_hit = next((h["url"] for h in hits if _site_matches_url(record.get("site"), h["url"])), None)
                if keyword_reformulation:
                    alt_queries = _extract_keyword_queries(question, record.get("site"))
                    want_second_search = site_hit is None or (int(str(record["id"])[:2], 16) % 5 < 2)
                    if want_second_search and alt_queries:
                        calls: list[ToolCall] = [
                            ToolCall("search_docs", {"query": alt_queries[0], "k": MAX_SEARCH_HITS}, True, "")
                        ]
                        if site_hit is not None:
                            calls.append(ToolCall("open_page", {"url": site_hit}, True, ""))
                            opened_urls.add(site_hit)
                        return ModelTurn("", calls)
                if hits and _site_matches_url(record.get("site"), hits[0]["url"]):
                    opened_urls.add(hits[0]["url"])
                    return ModelTurn("", [ToolCall("open_page", {"url": hits[0]["url"]}, True, "")])
            if turn == 3 and keyword_reformulation and not opened_urls:
                try:
                    hits = json.loads(messages[-1]["content"])
                except json.JSONDecodeError:
                    hits = []
                if isinstance(hits, list):
                    site_hit = next((h["url"] for h in hits if _site_matches_url(record.get("site"), h["url"])), None)
                    if site_hit is not None:
                        opened_urls.add(site_hit)
                        return ModelTurn("", [ToolCall("open_page", {"url": site_hit}, True, "")])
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
                followup = _choose_followup_query(
                    index,
                    question,
                    set(missing),
                    site=record.get("site"),
                    keyword_reformulation=keyword_reformulation,
                )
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
