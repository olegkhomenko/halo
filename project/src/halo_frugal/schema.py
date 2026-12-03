"""Page, manifest, and question-record types for the docs pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

DROP_REASONS = (
    "forbidden",
    "missing",
    "empty",
    "duplicate_url",
    "duplicate_text",
    "non_english",
    "excluded_path",
)
SPLITS = ("train", "val", "test", "fresh")
QUESTION_TYPES = ("exact_parameter", "multi_hop", "troubleshooting", "abstention")
ANSWERABLE_SINGLE = ("exact_parameter", "troubleshooting")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def record_id(domain: str, site: str, question: str, question_type: str) -> str:
    normalized = " ".join(question.lower().split())
    payload = f"{domain}\n{site}\n{normalized}\n{question_type}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def empty_manifest(budget_credits: int, matrix_cap_credits: int) -> dict[str, Any]:
    return {
        "budget_credits": budget_credits,
        "matrix_cap_credits": matrix_cap_credits,
        "spent_credits": 0,
        "sites": [],
        "pilot": None,
        "writer_freeze": None,
        "live_search": [],
    }


@dataclass
class SavedPage:
    url: str
    domain: str
    site: str
    status_code: int
    markdown: str
    kept: bool
    drop_reason: str | None
    content_hash: str | None
    fetched_at: str

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.drop_reason is not None and self.drop_reason not in DROP_REASONS:
            raise ValueError(f"unknown drop_reason {self.drop_reason}")
        return payload

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> SavedPage:
        return cls(
            url=data["url"],
            domain=data["domain"],
            site=data["site"],
            status_code=int(data["status_code"]),
            markdown=data.get("markdown") or "",
            kept=bool(data["kept"]),
            drop_reason=data.get("drop_reason"),
            content_hash=data.get("content_hash"),
            fetched_at=data["fetched_at"],
        )


def validate_record(record: dict[str, Any]) -> None:
    """Raise ValueError when a record misses the question-record schema."""
    required = (
        "id",
        "domain",
        "site",
        "split",
        "question_type",
        "question",
        "answer",
        "required_facts",
        "gold_urls",
        "gold_quotes",
        "is_answerable",
    )
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"record missing {missing}")
    extra = set(record) - set(required)
    if extra:
        raise ValueError(f"record has unknown fields {sorted(extra)}")
    if not isinstance(record["id"], str) or len(record["id"]) < 8:
        raise ValueError("id must be a string of at least 8 characters")
    if record["split"] not in SPLITS:
        raise ValueError(f"split {record['split']} is not one of {SPLITS}")
    qtype = record["question_type"]
    if qtype not in QUESTION_TYPES:
        raise ValueError(f"question_type {qtype} is not one of {QUESTION_TYPES}")
    if not isinstance(record["question"], str) or len(record["question"]) < 20:
        raise ValueError("question must be at least 20 characters")
    if not isinstance(record["answer"], str) or not record["answer"]:
        raise ValueError("answer must be a non-empty string")
    facts = record["required_facts"]
    quotes = record["gold_quotes"]
    urls = record["gold_urls"]
    if not isinstance(facts, list) or len(facts) > 3:
        raise ValueError("required_facts must be a list of at most 3 strings")
    if any(not isinstance(fact, str) or not fact for fact in facts):
        raise ValueError("required_facts entries must be non-empty strings")
    if not isinstance(urls, list) or len(urls) < 1 or len(set(urls)) != len(urls):
        raise ValueError("gold_urls must be a non-empty list of unique urls")
    if not isinstance(quotes, list):
        raise ValueError("gold_quotes must be a list")
    for entry in quotes:
        if set(entry) != {"url", "quote"}:
            raise ValueError("each gold_quotes entry has url and quote")
        if not isinstance(entry["quote"], str) or len(entry["quote"]) < 40:
            raise ValueError("each quote must be at least 40 characters")
    if qtype == "abstention":
        if record["is_answerable"] is not False or facts or quotes:
            raise ValueError("abstention rows are unanswered, with no facts and no quotes")
    elif qtype in ANSWERABLE_SINGLE:
        if record["is_answerable"] is not True or len(facts) < 1 or len(quotes) != 1 or len(urls) != 1:
            raise ValueError(f"{qtype} needs one fact, one quote, and one url")
    elif qtype == "multi_hop":
        if record["is_answerable"] is not True or len(facts) < 1 or len(quotes) < 2 or len(urls) < 2:
            raise ValueError("multi_hop needs facts and quotes from at least two urls")
