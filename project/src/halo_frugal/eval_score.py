"""Programmatic scores for one checkpoint on the published test split."""

from __future__ import annotations

import re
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


_URL = r"https?://[^\s<>\[\]()]+"
_SOURCE_LINE = re.compile(r"^\s*(?:sources?|citations?)\s*:\s*(.*)", re.IGNORECASE)
_MARKDOWN_CITATION = re.compile(r"\[[^\]]*\]\((" + _URL + r")\)|\((" + _URL + r")\)")


def answer_parts(answer: str) -> tuple[str, list[str]]:
    """Separate explicit source lines and inline citation links from the answer value."""
    lines = []
    urls = []

    def take_link(match: re.Match) -> str:
        urls.append(match.group(1) or match.group(2))
        return ""

    for line in answer.splitlines():
        source = _SOURCE_LINE.match(line)
        if source:
            urls.extend(re.findall(_URL, source.group(1)))
        else:
            lines.append(_MARKDOWN_CITATION.sub(take_link, line))
    return "\n".join(lines).strip(), list(dict.fromkeys(url.rstrip(".,;") for url in urls))


def score_record(
    record: dict[str, Any],
    output: dict[str, Any],
    pages_by_url: dict[str, str],
) -> dict[str, Any]:
    answer = str(output.get("answer") or "")
    value, citations = answer_parts(answer)
    question_type = record["question_type"]
    observations = output.get("observations", [])
    supported = []
    for citation in citations:
        quotes = [item["quote"] for item in record["gold_quotes"] if item["url"] == citation]
        page = pages_by_url.get(citation, "")
        for item in observations:
            if item["url"] != citation:
                continue
            view = page[item["start"]:item["end"]]
            if view == item["text"] and any(quote in view for quote in quotes):
                supported.append(citation)
                break
    point: dict[str, Any] = {
        "id": record["id"],
        "site": record["site"],
        "site": record["site"],
        "question_type": question_type,
        "answer": answer,
        "cited_urls": citations,
        "supported_urls": supported,
        "observations": [{key: item[key] for key in ("url", "start", "end")} for item in observations],
        "calls": output.get("calls", []),
        "budget_outcome": output.get("budget_outcome"),
        "exact_match": None,
        "fact_coverage": None,
        "troubleshooting_fact_coverage": None,
        "citation_precision": None,
        "abstention_correct": None,
        "total_tokens": int(output["total_tokens"]),
        "tool_calls": int(output["tool_calls"]),
        "wall_time_s": float(output["wall_time_s"]),
    }
    if question_type == "exact_parameter":
        point["exact_match"] = float(normalize_answer(value) == normalize_answer(record["answer"]))
    if question_type in ("multi_hop", "troubleshooting"):
        facts = record["required_facts"]
        key = "fact_coverage" if question_type == "multi_hop" else "troubleshooting_fact_coverage"
        point[key] = sum(fact in value for fact in facts) / len(facts) if facts else None
    if record["is_answerable"] and record["gold_quotes"]:
        point["citation_precision"] = len(supported) / len(citations) if citations else 0.0
    if question_type == "abstention":
        point["abstention_correct"] = float(abstention_hit(record, value))
    return point


def quality_of(point: dict[str, Any]) -> float | None:
    parts = [
        point[name]
        for name in ("exact_match", "fact_coverage", "citation_precision", "abstention_correct")
        if point[name] is not None
    ]
    return _mean(parts)


def _metrics(points: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metrics = {}
    for name, field in (
        ("exact_parameter", "exact_match"),
        ("multi_hop", "fact_coverage"),
        ("abstention_accuracy", "abstention_correct"),
        ("citation_precision", "citation_precision"),
        ("troubleshooting", "troubleshooting_fact_coverage"),
    ):
        values = [p[field] for p in points if p[field] is not None]
        metrics[name] = {"score_sum": sum(values), "denominator": len(values), "value": _mean(values)}
    return metrics


def score_dataset(
    records: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    pages_by_url: dict[str, str],
    *,
    seed: int,
    checkpoint: str,
) -> dict[str, Any]:
    """Score every row and report both the split and site denominators."""
    if not records:
        raise ValueError("cannot score an empty split")
    points = [score_record(record, outputs[record["id"]], pages_by_url) for record in records]
    metrics = _metrics(points)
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
        **{name: metric["value"] for name, metric in metrics.items()},
        "metrics": metrics,
        "site_metrics": {
            site: _metrics([point for point in points if point["site"] == site])
            for site in sorted({point["site"] for point in points})
        },
        "attempted": len(records),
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
