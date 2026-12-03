"""Programmatic scores for one checkpoint on the published test split."""

from __future__ import annotations

from typing import Any

from halo_frugal.verify import RecordCheckError, distinctive_fact

REFUSAL = "does not contain"


def normalize_answer(text: str) -> str:
    return " ".join(text.lower().split())


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def citation_hit(entry: dict[str, str], answer: str, cited_urls: list[str], pages_by_url: dict[str, str]) -> bool:
    """A gold quote hits when it is verbatim on its page and the answer cites that page or the quote."""
    quote = entry["quote"]
    url = entry["url"]
    page = pages_by_url.get(url, "")
    if quote not in page:
        return False
    return url in cited_urls or quote in answer


def abstention_hit(record: dict[str, Any], answer: str) -> bool:
    """A refusal that does not state the missing fact."""
    try:
        fact = distinctive_fact(record["question"])
    except RecordCheckError:
        return False
    refused = REFUSAL in answer.lower()
    return refused and fact not in answer


def score_record(
    record: dict[str, Any],
    output: dict[str, Any],
    pages_by_url: dict[str, str],
) -> dict[str, Any]:
    answer = str(output.get("answer") or "")
    cited = list(output.get("cited_urls") or [])
    question_type = record["question_type"]
    point: dict[str, Any] = {
        "id": record["id"],
        "question_type": question_type,
        "exact_match": None,
        "fact_coverage": None,
        "citation_precision": None,
        "abstention_correct": None,
        "total_tokens": int(output.get("total_tokens") or 0),
        "tool_calls": int(output.get("tool_calls") or 0),
        "wall_time_s": float(output.get("wall_time_s") or 0.0),
    }
    if question_type == "exact_parameter":
        point["exact_match"] = 1.0 if normalize_answer(answer) == normalize_answer(record["answer"]) else 0.0
    if question_type == "multi_hop":
        facts = record["required_facts"]
        point["fact_coverage"] = (
            sum(1 for fact in facts if fact in answer) / len(facts) if facts else 0.0
        )
    quotes = record["gold_quotes"]
    if record["is_answerable"] and quotes:
        hits = sum(1 for entry in quotes if citation_hit(entry, answer, cited, pages_by_url))
        point["citation_precision"] = hits / len(quotes)
    if question_type == "abstention":
        point["abstention_correct"] = 1.0 if abstention_hit(record, answer) else 0.0
    return point


def quality_of(point: dict[str, Any]) -> float | None:
    parts = [
        point[name]
        for name in ("exact_match", "fact_coverage", "citation_precision", "abstention_correct")
        if point[name] is not None
    ]
    return _mean(parts)


def score_dataset(
    records: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    pages_by_url: dict[str, str],
    *,
    seed: int,
    checkpoint: str,
) -> dict[str, Any]:
    """Primary block for FR-037. Every row is written, including a low score."""
    points = [score_record(record, outputs.get(record["id"], {}), pages_by_url) for record in records]
    exact = [point["exact_match"] for point in points if point["exact_match"] is not None]
    facts = [point["fact_coverage"] for point in points if point["fact_coverage"] is not None]
    citations = [
        point["citation_precision"] for point in points if point["citation_precision"] is not None
    ]
    abstention = [
        point["abstention_correct"] for point in points if point["abstention_correct"] is not None
    ]
    total_tokens = sum(point["total_tokens"] for point in points)
    tool_calls = sum(point["tool_calls"] for point in points)
    wall_time_s = sum(point["wall_time_s"] for point in points)
    malformed_calls = sum(
        int((outputs.get(record["id"]) or {}).get("malformed_calls") or 0) for record in records
    )
    quality_values = [value for value in (quality_of(point) for point in points) if value is not None]
    quality = _mean(quality_values)
    return {
        "seed": seed,
        "checkpoint": checkpoint,
        "exact_parameter": _mean(exact),
        "multi_hop": _mean(facts),
        "citation_precision": _mean(citations),
        "abstention_accuracy": _mean(abstention),
        "total_tokens": total_tokens,
        "tool_calls": tool_calls,
        "wall_time_s": wall_time_s,
        "malformed_calls": malformed_calls,
        "parsed_calls": tool_calls - malformed_calls,
        "total_calls": tool_calls,
        "quality_versus_cost": {
            "quality": quality,
            "total_tokens": total_tokens,
            "tool_calls": tool_calls,
            "wall_time_s": wall_time_s,
        },
        "per_task": points,
    }
