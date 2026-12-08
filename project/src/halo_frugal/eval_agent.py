"""Search and open loop over the local page index. An unparsed call is malformed."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halo_frugal.index_store import PageNotFoundError, open_page, search_docs, tokenize

TOOL_NAMES = ("search_docs", "open_page")
MAX_ROUNDS = 4
PASSAGE_CHARS = 2000
MAX_SEARCH_HITS = 5
Clock = Callable[[], float]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    parsed: bool
    raw: str


@dataclass
class ModelTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0


@dataclass
class EpisodeResult:
    answer: str
    total_tokens: int
    tool_calls: int
    malformed_calls: int
    observations: list[dict[str, Any]]
    budget_outcome: str
    wall_time_s: float
    calls: list[dict[str, Any]]

    def as_output(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "observations": self.observations,
            "budget_outcome": self.budget_outcome,
            "total_tokens": self.total_tokens,
            "tool_calls": self.tool_calls,
            "wall_time_s": self.wall_time_s,
            "malformed_calls": self.malformed_calls,
            "calls": self.calls,
        }


def normalize_call(name: str, arguments: Any, raw: str) -> ToolCall:
    if name not in TOOL_NAMES or not isinstance(arguments, dict):
        return ToolCall(name=name, arguments={}, parsed=False, raw=raw)
    if name == "search_docs":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolCall(name=name, arguments={}, parsed=False, raw=raw)
        k = arguments.get("k", 5)
        if type(k) is not int or not 1 <= k <= MAX_SEARCH_HITS:
            return ToolCall(name=name, arguments={}, parsed=False, raw=raw)
        return ToolCall(name=name, arguments={"query": query, "k": k}, parsed=True, raw=raw)
    url = arguments.get("url")
    if not isinstance(url, str) or not url.strip():
        return ToolCall(name="open_page", arguments={}, parsed=False, raw=raw)
    args = {"url": url}
    if "offset" in arguments:
        offset = arguments["offset"]
        if type(offset) is not int or offset < 0:
            return ToolCall(name=name, arguments={}, parsed=False, raw=raw)
        args["offset"] = offset
    return ToolCall(name="open_page", arguments=args, parsed=True, raw=raw)


def render_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """The assistant text the scorer parses and the warm-up traces teach."""
    payload = {"tool": name, "arguments": arguments}
    return "<tool_call>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_call>"


def assistant_history(turn: ModelTurn) -> str:
    """Assistant text to put back into the next turn, including the tool call."""
    blocks = [
        render_tool_call(call.name, call.arguments) for call in turn.tool_calls if call.parsed
    ]
    if not blocks:
        blocks = [call.raw for call in turn.tool_calls if call.raw]
    if turn.content.strip():
        blocks.append(turn.content.strip())
    return "\n".join(blocks)


def parse_tool_text(content: str) -> ToolCall | None:
    text = content.strip()
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return ToolCall(name="", arguments={}, parsed=False, raw=content)
    if not isinstance(payload, dict):
        return ToolCall(name="", arguments={}, parsed=False, raw=content)
    name = str(payload.get("tool") or payload.get("name") or "")
    arguments = payload.get("arguments", payload.get("args"))
    return normalize_call(name, arguments, content)


def page_passage(url: str, text: str, question: str, offset: int | None) -> dict[str, Any]:
    """Return the requested character range or the best lexical window for the question."""
    if offset is None:
        terms = set(tokenize(question))
        starts = range(0, max(1, len(text)), PASSAGE_CHARS // 2)
        offset = max(starts, key=lambda start: len(terms.intersection(tokenize(text[start:start + PASSAGE_CHARS]))))
    start = min(offset, len(text))
    end = min(start + PASSAGE_CHARS, len(text))
    return {"url": url, "start": start, "end": end, "length": len(text), "text": text[start:end]}


def run_episode(
    index_dir: Path,
    question: str,
    completer: Callable[[list[dict[str, str]], int], ModelTurn],
    *,
    seed: int,
    clock: Clock | None = None,
) -> EpisodeResult:
    """Run search_docs and open_page against `index_dir` only."""
    now = clock or time.perf_counter
    started = now()
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Look up the documentation with search_docs and open_page, then answer. "
                "A tool call is JSON with tool and arguments. You have four turns including your final answer. "
                "open_page returns a passage relevant to the question, or a passage at a requested character offset. "
                "Give a concise answer and list the URLs supporting it on a separate line beginning with Sources:."
            ),
        },
        {"role": "user", "content": question},
    ]
    total_tokens = 0
    tool_calls = 0
    malformed = 0
    observations: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    answer = ""
    outcome = "turn_limit"
    for _round in range(MAX_ROUNDS):
        turn = completer(messages, seed)
        total_tokens += int(turn.tokens)
        pending = list(turn.tool_calls)
        if not pending:
            parsed = parse_tool_text(turn.content)
            if parsed is not None:
                pending = [parsed]
        if not pending:
            answer = turn.content
            outcome = "answered" if answer.strip() else "empty_answer"
            break
        messages.append({"role": "assistant", "content": assistant_history(turn)})
        for call in pending:
            tool_calls += 1
            calls.append({"name": call.name, "parsed": call.parsed, "arguments": call.arguments})
            if not call.parsed:
                malformed += 1
                messages.append({"role": "tool", "content": "malformed tool call"})
                continue
            if call.name == "search_docs":
                hits = search_docs(
                    index_dir,
                    call.arguments["query"],
                    k=int(call.arguments.get("k") or 5),
                )
                messages.append({"role": "tool", "content": json.dumps(hits)})
                for hit in hits:
                    observations.append({"url": hit["url"], "start": 0, "end": len(hit["snippet"]), "text": hit["snippet"]})
                continue
            url = call.arguments["url"]
            try:
                text = open_page(index_dir, url)
            except PageNotFoundError as exc:
                messages.append({"role": "tool", "content": str(exc)})
                continue
            passage = page_passage(url, text, question, call.arguments.get("offset"))
            observations.append(passage)
            messages.append({"role": "tool", "content": json.dumps(passage, ensure_ascii=False)})
        else:
            continue
        break
    return EpisodeResult(
        answer=answer,
        total_tokens=total_tokens,
        tool_calls=tool_calls,
        malformed_calls=malformed,
        observations=observations,
        budget_outcome=outcome,
        wall_time_s=now() - started,
        calls=calls,
    )


class OfflineCompleter:
    """Deterministic stand-in. It does not load weights and does not open a socket."""

    def __call__(self, messages: list[dict[str, str]], seed: int) -> ModelTurn:
        del seed
        tool_turns = sum(1 for message in messages if message["role"] == "tool")
        question = messages[1]["content"] if len(messages) > 1 else ""
        if tool_turns == 0:
            raw = json.dumps({"tool": "search_docs", "arguments": {"query": question, "k": 3}})
            call = normalize_call("search_docs", {"query": question, "k": 3}, raw)
            return ModelTurn(content=raw, tool_calls=[call], tokens=8)
        if tool_turns == 1:
            hits = json.loads(messages[-1]["content"] or "[]")
            url = hits[0]["url"] if hits else ""
            raw = json.dumps({"tool": "open_page", "arguments": {"url": url}})
            call = normalize_call("open_page", {"url": url}, raw)
            return ModelTurn(content=raw, tool_calls=[call], tokens=8)
        return ModelTurn(content="The documentation does not contain the fact.", tokens=12)
