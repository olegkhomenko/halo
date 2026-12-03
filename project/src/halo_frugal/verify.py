"""Quotation and abstention checks. Near-duplicate removal is a later task."""

from __future__ import annotations

import re
from typing import Any

from halo_frugal.schema import validate_record

_FACT = re.compile(r'"([^"]{4,})"')


class RecordCheckError(ValueError):
    def __init__(self, record_id: str, message: str) -> None:
        self.record_id = record_id
        super().__init__(f"{record_id}: {message}")


def distinctive_fact(question: str) -> str:
    match = _FACT.search(question)
    if not match:
        raise RecordCheckError("unknown", "an abstention question must quote the missing fact")
    return match.group(1)


def verify_record(record: dict[str, Any], pages_by_url: dict[str, str]) -> None:
    """Raise RecordCheckError naming the record when a quote or abstention rule fails."""
    try:
        validate_record(record)
    except ValueError as exc:
        raise RecordCheckError(str(record.get("id") or "unknown"), str(exc)) from exc
    record_id = record["id"]
    if record["question_type"] == "abstention":
        try:
            fact = distinctive_fact(record["question"])
        except RecordCheckError as exc:
            raise RecordCheckError(record_id, str(exc).split(": ", 1)[-1]) from exc
        corpus = "\n".join(pages_by_url.values())
        if fact in corpus:
            raise RecordCheckError(record_id, "the abstention fact appears in the saved pages")
        for url in record["gold_urls"]:
            if url not in pages_by_url:
                raise RecordCheckError(record_id, f"examined url {url} is not a saved page")
        if "does not contain" not in record["answer"].lower():
            raise RecordCheckError(record_id, "the answer must say the documentation does not contain the fact")
        return
    seen: list[str] = []
    for entry in record["gold_quotes"]:
        url = entry["url"]
        quote = entry["quote"]
        page = pages_by_url.get(url)
        if page is None:
            raise RecordCheckError(record_id, f"quote url {url} is not a saved page")
        if quote not in page:
            raise RecordCheckError(record_id, "quote is not an exact substring of the saved page")
        if url not in seen:
            seen.append(url)
    if record["gold_urls"] != seen:
        raise RecordCheckError(record_id, "gold_urls must be the quote urls in first-seen order")
    if record["question_type"] == "multi_hop" and len(seen) < 2:
        raise RecordCheckError(record_id, "multi_hop quotes must come from two pages")
    for fact in record["required_facts"]:
        if not any(fact in entry["quote"] for entry in record["gold_quotes"]):
            raise RecordCheckError(record_id, f"required fact {fact!r} is missing from the quotes")
