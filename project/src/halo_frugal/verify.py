"""Quotation, abstention, and cross-split near-duplicate checks."""

from __future__ import annotations

import hashlib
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


HELD_OUT_RANK = {"fresh": 0, "test": 1, "val": 2, "train": 3}
_PERMUTATIONS = 64
_SHINGLE = 5
_BANDS = 16
_BAND_WIDTH = 4
NEAR_DUPLICATE_JACCARD = 0.8


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split())


def _shingles(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) < _SHINGLE:
        return [" ".join(words)]
    return [" ".join(words[index:index + _SHINGLE]) for index in range(len(words) - _SHINGLE + 1)]


def minhash_signature(question: str) -> tuple[int, ...]:
    """64-permutation MinHash over word 5-shingles of the normalized question."""
    grams = _shingles(normalize_question(question))
    if not grams:
        return tuple(2**64 - 1 for _ in range(_PERMUTATIONS))
    signature: list[int] = []
    for permutation in range(_PERMUTATIONS):
        smallest: int | None = None
        prefix = f"{permutation}\n".encode("utf-8")
        for gram in grams:
            digest = hashlib.sha256(prefix + gram.encode("utf-8")).digest()
            number = int.from_bytes(digest[:8], "big")
            if smallest is None or number < smallest:
                smallest = number
        signature.append(smallest if smallest is not None else 2**64 - 1)
    return tuple(signature)


def jaccard_estimate(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    matches = sum(1 for item, other in zip(left, right) if item == other)
    return matches / len(left)


def is_near_duplicate(left: str, right: str) -> bool:
    """Exact normalized match, or a MinHash Jaccard estimate of at least 0.8."""
    if normalize_question(left) == normalize_question(right):
        return True
    return jaccard_estimate(minhash_signature(left), minhash_signature(right)) >= NEAR_DUPLICATE_JACCARD


def _removal(removed: dict[str, Any], kept: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "removed_id": removed["id"],
        "removed_split": removed["split"],
        "kept_id": kept["id"],
        "kept_split": kept["split"],
        "score": score,
    }


def _candidate_indexes(signature: tuple[int, ...], buckets: dict[tuple, list[int]]) -> set[int]:
    found: set[int] = set()
    for band in range(_BANDS):
        start = band * _BAND_WIDTH
        key = (band, signature[start:start + _BAND_WIDTH])
        found.update(buckets.get(key, ()))
    return found


def _remember(signature: tuple[int, ...], index: int, buckets: dict[tuple, list[int]]) -> None:
    for band in range(_BANDS):
        start = band * _BAND_WIDTH
        key = (band, signature[start:start + _BAND_WIDTH])
        buckets.setdefault(key, []).append(index)


def dedupe_across_splits(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the more held-out row. Inside one split, keep the smaller id.

    Held-out order is fresh, then test, then val, then train.
    """
    ranked = sorted(
        records,
        key=lambda record: (HELD_OUT_RANK.get(record["split"], 9), record["id"]),
    )
    kept: list[dict[str, Any]] = []
    kept_signatures: list[tuple[int, ...]] = []
    by_normal: dict[str, int] = {}
    buckets: dict[tuple, list[int]] = {}
    removals: list[dict[str, Any]] = []
    for record in ranked:
        signature = minhash_signature(record["question"])
        normal = normalize_question(record["question"])
        match_at = by_normal.get(normal)
        score = 1.0
        if match_at is None:
            for index in _candidate_indexes(signature, buckets):
                estimate = jaccard_estimate(signature, kept_signatures[index])
                if estimate >= NEAR_DUPLICATE_JACCARD:
                    match_at = index
                    score = estimate
                    break
        if match_at is not None:
            removals.append(_removal(record, kept[match_at], score))
            continue
        by_normal[normal] = len(kept)
        _remember(signature, len(kept), buckets)
        kept.append(record)
        kept_signatures.append(signature)
    return kept, removals


def omit_against_protected(
    rows: list[dict[str, Any]],
    protected: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop `rows` that near-duplicate a protected row. Protected rows stay as they are."""
    kept_protected: list[dict[str, Any]] = []
    signatures: list[tuple[int, ...]] = []
    by_normal: dict[str, int] = {}
    buckets: dict[tuple, list[int]] = {}
    for record in protected:
        signature = minhash_signature(record["question"])
        by_normal[normalize_question(record["question"])] = len(kept_protected)
        _remember(signature, len(kept_protected), buckets)
        kept_protected.append(record)
        signatures.append(signature)
    kept: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    for record in rows:
        signature = minhash_signature(record["question"])
        normal = normalize_question(record["question"])
        match_at = by_normal.get(normal)
        score = 1.0
        if match_at is None:
            for index in _candidate_indexes(signature, buckets):
                estimate = jaccard_estimate(signature, signatures[index])
                if estimate >= NEAR_DUPLICATE_JACCARD:
                    match_at = index
                    score = estimate
                    break
        if match_at is not None:
            omitted.append(_removal(record, kept_protected[match_at], score))
            continue
        kept.append(record)
    return kept, omitted
