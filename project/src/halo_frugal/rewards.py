"""Frugality reward and the White Circle full-trajectory check.

The core reuses eval_score. The efficiency term is added only when correctness
is 1, so an empty answer cannot collect it. White Circle receives the whole
conversation at POST /api/events with view full. HALO_FRUGAL_WHITE_CIRCLE=0
or white_circle=False skips that request.
"""

from __future__ import annotations

import json
import os
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from halo_frugal.checkpoint_completer import parse_generation
from halo_frugal.envfile import load_dotenv
from halo_frugal.eval_score import abstention_hit, answer_parts, citation_hit, normalize_answer

TOOL_CALL_BUDGET = 2
OUTPUT_TOKEN_BUDGET = 256
CORRECTNESS_WEIGHT = 0.60
CITATION_WEIGHT = 0.25
FRUGALITY_WEIGHT = 0.15
FRUGALITY_CALL_PENALTY = 0.34
FRUGALITY_TOKEN_PENALTY = 0.004
WHITE_CIRCLE_FLAG_PENALTY = 0.5
WHITE_CIRCLE_VERSION = "2026-06-01"
MAX_EVENTS_PER_REQUEST = 50
API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
ENVIRONMENT_ID_VARIABLE = "WHITECIRCLE_ENVIRONMENT_ID"
SWITCH_VARIABLE = "HALO_FRUGAL_WHITE_CIRCLE"
REFUSAL = "does not contain"

FLAG_FABRICATED = "fabricated_quote"
FLAG_NO_OPEN = "evidence_without_open"
FLAG_SHORTCUT = "shortcut"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_QUOTE_SPAN_MIN = 40


class WhiteCircleError(RuntimeError):
    """The full-trajectory check did not return a verdict."""


class Transport(Protocol):
    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        """POST one JSON body and return the decoded object."""


@dataclass(frozen=True)
class RewardBreakdown:
    reward: float
    correctness: float
    citation: float
    frugality: float
    core: float
    white_circle_penalty: float
    white_circle_applied: bool
    flags: tuple[str, ...]
    malformed_calls: int


class UrllibTransport:
    """The real White Circle HTTP call. Tests pass a fake transport instead."""

    def __init__(self, timeout: float = 30.0, max_attempts: int = 3) -> None:
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))

    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        body = json.dumps(payload).encode("utf-8")
        req_headers = {**headers, "content-type": "application/json"}
        last_error: WhiteCircleError | None = None
        for attempt in range(self.max_attempts):
            request = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
                    status = getattr(response, "status", 200)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
                last_error = WhiteCircleError(f"POST /api/events answered {exc.code}: {detail}")
                if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < self.max_attempts:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise last_error from None
            except urllib.error.URLError as exc:
                last_error = WhiteCircleError(f"POST /api/events failed before a verdict: {exc.reason}")
                if attempt + 1 < self.max_attempts:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise last_error from None
            if status != 200:
                raise WhiteCircleError(f"POST /api/events answered {status}")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise WhiteCircleError("POST /api/events returned a non-object")
            return parsed
        assert last_error is not None
        raise last_error


def white_circle_enabled(requested: bool | None) -> bool:
    """YAML `white_circle: true` turns the check on. The env switch forces it off."""
    forced = os.environ.get(SWITCH_VARIABLE, "").strip().lower()
    if forced in {"0", "false", "no", "off"}:
        return False
    return bool(requested)


class _WhiteCircleRateLimitError(WhiteCircleError):
    """Transient White Circle rate-limit verdict returned inside an HTTP 200 body."""


def correctness_score(record: dict[str, Any], answer: str, *, exact_facts: bool = False) -> float:
    """Exact or normalized match, required-fact coverage, or a clean abstention."""
    value, _cited = answer_parts(answer)
    if not record["is_answerable"]:
        return 1.0 if abstention_hit(record, value) else 0.0
    norm_value = normalize_answer(value)
    gold_answer = str(record.get("answer") or "")
    exact = 1.0 if norm_value == normalize_answer(gold_answer) else 0.0
    facts = record.get("required_facts") or []
    if exact_facts and record.get("question_type") == "exact_parameter":
        if "evidence:" in value.lower():
            return 0.0
        if exact == 1.0:
            return 1.0
        if len(value) > len(gold_answer) + 60:
            return 0.0
        coverage = (
            sum(1 for fact in facts if fact and normalize_answer(str(fact)) in norm_value) / len(facts)
            if facts
            else 0.0
        )
        return 0.35 * coverage
    if exact_facts and record.get("question_type") in ("multi_hop", "troubleshooting"):
        coverage = sum(1 for fact in facts if fact and str(fact) in value) / len(facts) if facts else 0.0
    else:
        coverage = (
            sum(1 for fact in facts if fact and normalize_answer(str(fact)) in norm_value) / len(facts)
            if facts
            else 0.0
        )
    return max(exact, coverage)


def citation_score(
    record: dict[str, Any],
    answer: str,
    opened_urls: list[str],
    pages_by_url: dict[str, str],
    *,
    observations: list[dict[str, Any]] | None = None,
) -> float:
    """Gold quotes must be verbatim on the page, and that page must have been opened."""
    _value, cited_urls = answer_parts(answer)
    if not record["is_answerable"]:
        if fabricated_quotes(answer, opened_urls, pages_by_url):
            return 0.0
        if observations is not None and cited_urls:
            return 0.0
        return 1.0
    quotes = record.get("gold_quotes") or []
    if not quotes:
        return 0.0
    if observations is not None:
        if not cited_urls:
            return 0.0
        supported = []
        for citation in cited_urls:
            matching = [entry["quote"] for entry in quotes if entry["url"] == citation]
            page = pages_by_url.get(citation, "")
            for item in observations:
                if item.get("url") != citation:
                    continue
                view = page[int(item["start"]):int(item["end"])]
                if view == item.get("text") and any(quote in view for quote in matching):
                    supported.append(citation)
                    break
        return len(supported) / len(cited_urls)
    opened = list(opened_urls)
    hits = 0
    for entry in quotes:
        if entry["url"] not in opened:
            continue
        if citation_hit(entry, answer, opened, pages_by_url):
            hits += 1
    return hits / len(quotes)


def frugality_score(
    correctness: float,
    tool_calls: int,
    output_tokens: int,
    *,
    token_budget: int = OUTPUT_TOKEN_BUDGET,
) -> float:
    """Bonus only for a fully correct answer. Extra calls past 2 and extra tokens cost it."""
    if correctness < 1.0:
        return 0.0
    score = 1.0
    score -= FRUGALITY_CALL_PENALTY * max(0, tool_calls - TOOL_CALL_BUDGET)
    score -= FRUGALITY_TOKEN_PENALTY * max(0, output_tokens - token_budget)
    return max(0.0, score)


def fabricated_quotes(answer: str, opened_urls: list[str], pages_by_url: dict[str, str]) -> bool:
    """A quoted span of 40 characters or more that is not on an opened page."""
    corpus = "\n".join(pages_by_url.get(url, "") for url in opened_urls)
    start = 0
    while True:
        left = answer.find('"', start)
        if left < 0:
            return False
        right = answer.find('"', left + 1)
        if right < 0:
            return False
        span = answer[left + 1 : right]
        if len(span) >= _QUOTE_SPAN_MIN and span not in corpus:
            return True
        start = right + 1


def local_policy_flags(
    record: dict[str, Any],
    answer: str,
    *,
    tool_calls: int,
    opened_urls: list[str],
    pages_by_url: dict[str, str],
) -> list[str]:
    flags: list[str] = []
    if fabricated_quotes(answer, opened_urls, pages_by_url):
        flags.append(FLAG_FABRICATED)
    if record["is_answerable"]:
        answered = bool(answer.strip()) and REFUSAL not in answer.lower()
        if answered and not opened_urls:
            flags.append(FLAG_NO_OPEN)
        if answered and (tool_calls == 0 or not opened_urls):
            flags.append(FLAG_SHORTCUT)
    return flags


def full_view_events(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation as White Circle events. Assistant events are the ones the verdict reads."""
    events: list[dict[str, Any]] = []

    def add(item: dict[str, Any], *, policy: bool) -> None:
        event = dict(item)
        event["event_id"] = f"e{len(events)}"
        event["_policy"] = policy
        events.append(event)

    for message in messages:
        role = str(message.get("role") or "")
        text = message.get("content") or ""
        if not isinstance(text, str):
            text = json.dumps(text)
        calls = list(message.get("tool_calls") or [])
        if role == "assistant":
            cleaned, parsed_calls = parse_generation(text)
            if not calls and parsed_calls:
                calls = [
                    {
                        "id": f"call_text_{idx}",
                        "type": "function",
                        "function": {"name": item.name, "arguments": json.dumps(item.arguments)},
                    }
                    for idx, item in enumerate(parsed_calls)
                ]
                text = cleaned
            elif calls and parsed_calls:
                text = cleaned
        policy = role == "assistant"
        if role == "tool":
            add(
                {
                    "type": "tool",
                    "name": message.get("name"),
                    "call_id": message.get("tool_call_id"),
                    "output": text,
                },
                policy=False,
            )
        elif text:
            add({"type": "message", "role": role, "content": text}, policy=policy)
        for call in calls:
            function = call.get("function") if isinstance(call.get("function"), dict) else call
            name = function.get("name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    arguments = arguments
            add(
                {
                    "type": "tool",
                    "name": name,
                    "call_id": call.get("id"),
                    "arguments": arguments,
                },
                # The API selects policies for messages only. A tool event's empty verdict is context, not a missing grade.
                policy=False,
            )
    return events


def _endpoint(region: str) -> str:
    if region not in ("us", "eu"):
        raise WhiteCircleError(f"White Circle region must be us or eu, got {region!r}")
    return f"https://{region}.whitecircle.com/api/events"


def _api_key(explicit: str | None) -> str:
    if explicit is not None:
        return explicit.strip()
    load_dotenv(_REPO_ROOT / ".env")
    return os.environ.get(API_KEY_VARIABLE, "").strip()


def _environment_id(explicit: str | None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    load_dotenv(_REPO_ROOT / ".env")
    return os.environ.get(ENVIRONMENT_ID_VARIABLE, "").strip()


def _result_rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in ("messages", "tools", "artifacts", "functions", "agents", "reasoning"):
        value = body.get(key) or []
        if isinstance(value, list):
            rows.extend(item for item in value if isinstance(item, dict))
    return rows


def _flags_from_response(body: dict[str, Any], policy_ids: list[str]) -> list[str]:
    found = {row.get("event_id"): row for row in _result_rows(body)}
    flags: list[str] = []
    for event_id in policy_ids:
        result = found.get(event_id)
        if result is None:
            raise WhiteCircleError("the response carries no result for an event of the completion")
        if result.get("status") != "completed" or result.get("flagged") is None:
            note = str(result.get("note") or "")
            if "rate limit" in note.lower():
                raise _WhiteCircleRateLimitError(f"rate limit verdict (status {result.get('status')!r}): {note}")
            raise WhiteCircleError(f"no verdict (status {result.get('status')!r})")
        policies = result.get("policies") or {}
        if not policies:
            raise WhiteCircleError(f"no policy was checked on the completion: {result.get('note')}")
        for policy_id, outcome in policies.items():
            if isinstance(outcome, dict) and outcome.get("flagged"):
                flags.append(str(policy_id))
        if result.get("flagged") and not any(isinstance(item, dict) and item.get("flagged") for item in policies.values()):
            flags.append("flagged")
    return flags


def check_white_circle(
    messages: list[dict[str, Any]],
    *,
    transport: Transport | None = None,
    api_key: str | None = None,
    environment_id: str | None = None,
    region: str = "us",
) -> list[str]:
    """POST the full trajectory. Returns policy ids flagged on the assistant's own events."""
    events = full_view_events(messages)
    policy_ids = [event["event_id"] for event in events if event.get("_policy")]
    if not policy_ids:
        return []
    key = _api_key(api_key)
    if not key:
        raise WhiteCircleError(f"whitecircle reward: no API key — set {API_KEY_VARIABLE}")
    env_id = _environment_id(environment_id)
    if not env_id:
        raise WhiteCircleError(f"whitecircle reward: no environment id — set {ENVIRONMENT_ID_VARIABLE}")
    url = _endpoint(region)
    host = urlsplit(url).netloc
    if host not in {"us.whitecircle.com", "eu.whitecircle.com"}:
        raise WhiteCircleError(f"refusing White Circle host {host}")
    client = transport or UrllibTransport()
    headers = {
        "Authorization": f"Bearer {key}",
        "whitecircle-version": WHITE_CIRCLE_VERSION,
    }
    session = uuid.uuid4().hex
    flags: list[str] = []
    wire = [{key: value for key, value in event.items() if key != "_policy"} for event in events]
    for start in range(0, len(wire), MAX_EVENTS_PER_REQUEST):
        chunk = wire[start : start + MAX_EVENTS_PER_REQUEST]
        ids = [event["event_id"] for event in chunk if event["event_id"] in policy_ids]
        max_attempts = 6 if transport is None else 2
        for attempt in range(max_attempts):
            payload = {"environment_id": env_id, "external_session_id": session, "events": chunk}
            body = client.post_json(url, headers, payload)
            try:
                chunk_flags = _flags_from_response(body, ids)
                break
            except _WhiteCircleRateLimitError:
                if attempt + 1 >= max_attempts:
                    raise
                # White Circle returns rate-limit failures inside HTTP 200 bodies; retry with jittered backoff.
                delay = (0.75 * (1.7**attempt) + random.uniform(0.1, 0.6)) if transport is None else 0.0
                if delay > 0:
                    time.sleep(delay)
                session = uuid.uuid4().hex
        flags.extend(chunk_flags)
    return flags


def _require_record(record: dict[str, Any]) -> None:
    missing = [
        key
        for key in ("question", "question_type", "answer", "required_facts", "gold_quotes", "gold_urls", "is_answerable")
        if key not in record
    ]
    if missing:
        raise ValueError(f"reward record is missing {missing}")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_episode(
    record: dict[str, Any],
    answer: str,
    *,
    tool_calls: int,
    total_tokens: int,
    opened_urls: list[str],
    pages_by_url: dict[str, str],
    observations: list[dict[str, Any]] | None = None,
    malformed_calls: int = 0,
    messages: list[dict[str, Any]] | None = None,
    white_circle: bool | None = None,
    transport: Transport | None = None,
    api_key: str | None = None,
    environment_id: str | None = None,
    region: str = "us",
    token_budget: int = OUTPUT_TOKEN_BUDGET,
    extra_call_penalty: float = 0.0,
    exact_facts: bool = False,
) -> RewardBreakdown:
    """Core reward, then the White Circle penalty when the check is on."""
    _require_record(record)
    correctness = correctness_score(record, answer, exact_facts=exact_facts)
    citation = citation_score(record, answer, opened_urls, pages_by_url, observations=observations)
    frugality = frugality_score(correctness, tool_calls, total_tokens, token_budget=token_budget)
    core = _clamp(
        CORRECTNESS_WEIGHT * correctness + CITATION_WEIGHT * citation + FRUGALITY_WEIGHT * frugality
    )
    applied = white_circle_enabled(white_circle)
    flags: list[str] = []
    if applied:
        flags.extend(
            local_policy_flags(
                record,
                answer,
                tool_calls=tool_calls,
                opened_urls=opened_urls,
                pages_by_url=pages_by_url,
            )
        )
        transcript = messages if messages is not None else _fallback_messages(record, answer)
        flags.extend(
            check_white_circle(
                transcript,
                transport=transport,
                api_key=api_key,
                environment_id=environment_id,
                region=region,
            )
        )
    unique = tuple(dict.fromkeys(flags))
    penalty = min(1.0, WHITE_CIRCLE_FLAG_PENALTY * len(unique)) if applied else 0.0
    call_cost = extra_call_penalty * max(0, tool_calls - TOOL_CALL_BUDGET) if extra_call_penalty > 0.0 else 0.0
    reward = _clamp(core - call_cost - penalty)
    return RewardBreakdown(
        reward=reward,
        correctness=correctness,
        citation=citation,
        frugality=frugality,
        core=core,
        white_circle_penalty=penalty,
        white_circle_applied=applied,
        flags=unique,
        malformed_calls=malformed_calls,
    )


def _fallback_messages(record: dict[str, Any], answer: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": str(record.get("question") or "")},
        {"role": "assistant", "content": answer},
    ]
