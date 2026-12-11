"""Multi-turn docs environment over the local page index.

search_docs and open_page read index_store only. A training run registers
DocsIndexEnvironment under the name docs_index; that class is built on first
use inside the Halo image and is not imported with this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halo_frugal.checkpoint_completer import parse_generation
from halo_frugal.eval_agent import (
    PASSAGE_CHARS,
    SYSTEM_PROMPT,
    ToolCall,
    normalize_call,
    page_passage,
    parse_tool_text,
)
from halo_frugal.index_store import PageNotFoundError, open_page, search_docs

ENVIRONMENT_NAME = "docs_index"
DEFAULT_MAX_TURNS = 4
DEFAULT_OBSERVATION_CHARS = 4096

_HALO_CLASS: type | None = None


@dataclass
class EpisodeState:
    """One trajectory. Counts live here so one environment can run many episodes."""

    question: str
    messages: list[dict[str, Any]]
    record: dict[str, Any] | None = None
    tool_calls: int = 0
    total_tokens: int = 0
    opened_urls: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    malformed_calls: int = 0
    answer: str = ""
    done: bool = False
    truncated: bool = False
    turns: int = 0

    def as_output(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "cited_urls": list(self.opened_urls),
            "observations": list(self.observations),
            "total_tokens": self.total_tokens,
            "tool_calls": self.tool_calls,
            "malformed_calls": self.malformed_calls,
            "opened_urls": list(self.opened_urls),
        }


def pages_by_url(index_dir: Path) -> dict[str, str]:
    documents = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
    return {item["url"]: item["markdown"] for item in documents}


def coerce_calls(content: str, tool_calls: list[Any] | None) -> list[ToolCall]:
    """Native tool-call objects, `<tool_call>` blocks, or one JSON object in assistant text."""
    if tool_calls:
        calls: list[ToolCall] = []
        for raw in tool_calls:
            if isinstance(raw, ToolCall):
                calls.append(raw)
                continue
            if not isinstance(raw, dict):
                calls.append(ToolCall(name="", arguments={}, parsed=False, raw=str(raw)))
                continue
            function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
            name = str(function.get("name") or raw.get("name") or "")
            arguments = function.get("arguments") if function else raw.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    arguments = None
            calls.append(normalize_call(name, arguments, json.dumps(raw)))
        return calls
    _visible, parsed = parse_generation(content)
    if parsed:
        return parsed
    fallback = parse_tool_text(content)
    return [fallback] if fallback is not None else []


def observation_for(
    index_dir: Path,
    call: ToolCall,
    *,
    limit: int,
    mode: str,
    question: str = "",
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Run one parsed call. Returns `(tool_text, opened_url, passage_observation)`."""
    del limit
    if not call.parsed:
        return "malformed tool call", None, None
    if call.name == "search_docs":
        hits = search_docs(index_dir, call.arguments["query"], k=int(call.arguments.get("k") or 5), mode=mode)
        return json.dumps(hits), None, None
    url = call.arguments["url"]
    try:
        text = open_page(index_dir, url)
    except PageNotFoundError as exc:
        return str(exc), None, None
    offset = call.arguments.get("offset")
    passage = page_passage(url, text, question, offset if isinstance(offset, int) else None)
    return json.dumps(passage, ensure_ascii=False), url, passage


class DocsToolEnvironment:
    """search_docs and open_page against a local index. No network."""

    def __init__(
        self,
        index_dir: Path | str,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        observation_chars: int = DEFAULT_OBSERVATION_CHARS,
        index_mode: str = "bm25",
    ) -> None:
        self.index_dir = Path(index_dir)
        if not (self.index_dir / "documents.json").is_file():
            raise FileNotFoundError(f"index documents.json is missing under {self.index_dir}")
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        if index_mode not in ("bm25", "hybrid"):
            raise ValueError(f"index mode {index_mode} is not available; use bm25 or hybrid")
        self.max_turns = max_turns
        self.observation_chars = observation_chars
        self.index_mode = index_mode

    def reset(self, question: str, record: dict[str, Any] | None = None) -> EpisodeState:
        return EpisodeState(
            question=question,
            record=record,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )

    def step(
        self,
        state: EpisodeState,
        content: str,
        tool_calls: list[Any] | None = None,
        *,
        tokens: int = 0,
    ) -> EpisodeState:
        """Apply one model turn. A turn with no call is the final answer."""
        if state.done:
            return state
        state.turns += 1
        state.total_tokens += int(tokens)
        calls = coerce_calls(content, tool_calls)
        state.messages.append({"role": "assistant", "content": content, "tool_calls": _wire_calls(calls)})
        if not calls:
            state.answer = content
            state.done = True
            return state
        for index, call in enumerate(calls):
            state.tool_calls += 1
            if not call.parsed:
                state.malformed_calls += 1
                state.messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "tool_call_id": f"call_{state.turns}_{index}",
                        "content": "malformed tool call",
                    }
                )
                continue
            text, opened, passage = observation_for(
                self.index_dir,
                call,
                limit=self.observation_chars,
                mode=self.index_mode,
                question=state.question,
            )
            if opened and opened not in state.opened_urls:
                state.opened_urls.append(opened)
            if passage is not None:
                state.observations.append(passage)
            state.messages.append(
                {
                    "role": "tool",
                    "name": call.name,
                    "tool_call_id": f"call_{state.turns}_{index}",
                    "content": text,
                }
            )
        if state.turns >= self.max_turns:
            state.done = True
            state.truncated = True
        return state


def _wire_calls(calls: list[ToolCall]) -> list[dict[str, Any]]:
    wired = []
    for index, call in enumerate(calls):
        wired.append(
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
        )
    return wired


def ensure_halo_environment() -> type:
    """Build the Halo EnvironmentBase subclass. Importing this module does not import Halo."""
    global _HALO_CLASS
    if _HALO_CLASS is not None:
        return _HALO_CLASS

    from halo.environments.episodes.episode_keys import (  # noqa: PLC0415
        COMPLETED_KEY,
        CONTEXT_KEY,
        EPISODE_INVALID_KEY,
        EPISODE_INVALID_REASON_KEY,
    )
    from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: PLC0415
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment  # noqa: PLC0415
    from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY, initial_tool_counters  # noqa: PLC0415
    from halo.environments.tools.definitions import (  # noqa: PLC0415
        NativeTool,
        NativeToolRegistry,
        ToolArgumentError,
        ToolParameter,
    )
    from halo.inference.response import ENGINE_CUT_FINISH_REASONS  # noqa: PLC0415

    from halo_frugal.rewards import (  # noqa: PLC0415
        OUTPUT_TOKEN_BUDGET,
        REFUSAL,
        TOOL_CALL_BUDGET,
        WhiteCircleError,
        score_episode,
    )

    def _parse_k(value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            if isinstance(value, str) and value.strip().isdigit():
                value = int(value.strip())
            else:
                raise ToolArgumentError("search_docs: k must be an integer")
        if int(value) < 1:
            raise ToolArgumentError("search_docs: k must be >= 1")
        return int(value)

    def _parse_offset(value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            if isinstance(value, str) and value.strip().isdigit():
                value = int(value.strip())
            else:
                raise ToolArgumentError("open_page: offset must be a non-negative integer")
        if int(value) < 0:
            raise ToolArgumentError("open_page: offset must be >= 0")
        return int(value)

    def _question_from_prompt(prompt: str | list[dict[str, str]], context: dict[str, Any] | None) -> str:
        if context and isinstance(context.get("question"), str) and context["question"].strip():
            return context["question"]
        if isinstance(prompt, str):
            return prompt
        for message in reversed(prompt):
            if message.get("role") == "user":
                return str(message.get("content") or "")
        return ""

    class DocsIndexEnvironment(NativeToolUseEnvironment):
        """Native tool-use over the local index. Registered as docs_index."""

        DEFAULT_MAX_TURNS = DEFAULT_MAX_TURNS
        DEFAULT_TOOL_SUCCESS_REWARD = 0.0
        DEFAULT_TOOL_ERROR_PENALTY = 0.0
        requires_answer = True

        def __init__(
            self,
            index_dir: str,
            white_circle: bool = False,
            white_circle_environment_id: str = "",
            white_circle_region: str = "us",
            index_mode: str = "bm25",
            token_budget: int = OUTPUT_TOKEN_BUDGET,
            extra_call_penalty: float = 0.0,
            exact_facts: bool = False,
            premature_abstention_penalty: float = 0.0,
            multihop_call_budget: int = TOOL_CALL_BUDGET,
            exempt_offset_calls: bool = False,
            **kwargs: Any,
        ) -> None:
            self.index_dir = Path(index_dir)
            if not (self.index_dir / "documents.json").is_file():
                raise FileNotFoundError(f"index documents.json is missing under {self.index_dir}")
            if index_mode not in ("bm25", "hybrid"):
                raise ValueError(f"index mode {index_mode} is not available; use bm25 or hybrid")
            self.index_mode = index_mode
            self.white_circle = bool(white_circle)
            self.white_circle_environment_id = white_circle_environment_id
            self.white_circle_region = white_circle_region
            self.token_budget = int(token_budget)
            self.extra_call_penalty = float(extra_call_penalty)
            self.exact_facts = bool(exact_facts)
            self.premature_abstention_penalty = float(premature_abstention_penalty)
            self.multihop_call_budget = int(multihop_call_budget)
            self.exempt_offset_calls = bool(exempt_offset_calls)
            self._pages = pages_by_url(self.index_dir)
            registry = NativeToolRegistry()
            registry.register(
                NativeTool(
                    name="search_docs",
                    description="Search the local documentation index and return url, title, score, and snippet.",
                    parameters=[
                        ToolParameter(name="query", type="string", description="Search query"),
                        ToolParameter(name="k", type="integer", description="How many hits to return", required=False),
                    ],
                    handler=self._search_docs,
                )
            )
            registry.register(
                NativeTool(
                    name="open_page",
                    description="Read a passage of a saved page. Omit offset for the passage closest to the question.",
                    parameters=[
                        ToolParameter(name="url", type="string", description="Page url"),
                        ToolParameter(
                            name="offset",
                            type="integer",
                            description="Optional character offset to read from",
                            required=False,
                        ),
                    ],
                    handler=self._open_page,
                )
            )
            kwargs.setdefault("max_observation_chars", DEFAULT_OBSERVATION_CHARS)
            super().__init__(tool_registry=registry, system_prompt=SYSTEM_PROMPT, **kwargs)

        def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None):
            return self._init_trajectory(
                prompt,
                context,
                system_prompt=self.system_prompt,
                extra_info={
                    **initial_tool_counters(self.tool_budgets),
                    "question": _question_from_prompt(prompt, context),
                    "opened_urls": [],
                    "search_queries": [],
                    "observations": [],
                    "offset_calls": 0,
                    "malformed_calls": 0,
                    "total_tokens": 0,
                },
            )

        def _search_docs(self, query: str, k: int = 5) -> str:
            if not isinstance(query, str) or not query.strip():
                raise ToolArgumentError("search_docs: missing a required argument: 'query'")
            trajectory = type(self).active_trajectory()
            if trajectory is not None:
                norm_q = " ".join(query.strip().lower().split())
                trajectory.info.setdefault("search_queries", []).append(norm_q)
            text, _opened, _passage = observation_for(
                self.index_dir,
                ToolCall(name="search_docs", arguments={"query": query, "k": _parse_k(k)}, parsed=True, raw=""),
                limit=PASSAGE_CHARS,
                mode=self.index_mode,
            )
            return text

        def _open_page(self, url: str, offset: int | None = None) -> str:
            if not isinstance(url, str) or not url.strip():
                raise ToolArgumentError("open_page: missing a required argument: 'url'")
            parsed_offset = _parse_offset(offset)
            args: dict[str, Any] = {"url": url}
            if parsed_offset is not None:
                args["offset"] = parsed_offset
            trajectory = type(self).active_trajectory()
            question = str(trajectory.info.get("question") or "") if trajectory is not None else ""
            text, opened, passage = observation_for(
                self.index_dir,
                ToolCall(name="open_page", arguments=args, parsed=True, raw=""),
                limit=PASSAGE_CHARS,
                mode=self.index_mode,
                question=question,
            )
            if trajectory is not None:
                if parsed_offset is not None:
                    trajectory.info["offset_calls"] = int(trajectory.info.get("offset_calls") or 0) + 1
                if opened:
                    urls = trajectory.info.setdefault("opened_urls", [])
                    if opened not in urls:
                        urls.append(opened)
                if passage is not None:
                    trajectory.info.setdefault("observations", []).append(passage)
            return text

        def _account_tool_result(self, result, trajectory) -> float:
            if not result.success and (result.unknown_tool or result.refused):
                trajectory.info["malformed_calls"] = int(trajectory.info.get("malformed_calls") or 0) + 1
            return super()._account_tool_result(result, trajectory)

        def _step_single(self, trajectory, action: str, context: dict[str, Any] | None = None):
            ctx = dict(context or {})
            token_ids = ctx.get("token_ids")
            if token_ids:
                trajectory.info["total_tokens"] = int(trajectory.info.get("total_tokens") or 0) + len(token_ids)
            if not ctx.get("tool_calls") and ctx.get("finish_reason") not in ENGINE_CUT_FINISH_REASONS:
                parsed_calls = coerce_calls(action, None)
                if parsed_calls:
                    ctx["tool_calls"] = _wire_calls(parsed_calls)
            return super()._step_single(trajectory, action, ctx)

        def _tool_use_shaping(self, trajectory) -> float:
            shaping = super()._tool_use_shaping(trajectory)
            ctx = trajectory.info.get(CONTEXT_KEY) or {}
            if self.extra_call_penalty > 0.0:
                calls = int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY) or 0)
                if self.exempt_offset_calls:
                    calls = max(0, calls - int(trajectory.info.get("offset_calls") or 0))
                budget = (
                    self.multihop_call_budget
                    if ctx.get("question_type") == "multi_hop"
                    else TOOL_CALL_BUDGET
                )
                shaping -= self.extra_call_penalty * max(0, calls - budget)
            if self.premature_abstention_penalty > 0.0:
                answer = trajectory.info.get("final_response") or "" if trajectory.info.get(COMPLETED_KEY) else ""
                if ctx.get("is_answerable") and REFUSAL in answer.lower():
                    distinct_searches = len(set(trajectory.info.get("search_queries") or []))
                    if distinct_searches < 2:
                        shaping -= self.premature_abstention_penalty
            return shaping

        def _grade_episode(self, trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
            ctx = dict(context or trajectory.info.get(CONTEXT_KEY) or {})
            answer = trajectory.info.get("final_response") or "" if trajectory.info.get(COMPLETED_KEY) else ""
            messages = [message.to_dict() for message in trajectory.messages]
            try:
                breakdown = score_episode(
                    ctx,
                    answer,
                    tool_calls=int(trajectory.info.get(TOTAL_TOOL_CALLS_KEY) or 0),
                    total_tokens=int(trajectory.info.get("total_tokens") or 0),
                    opened_urls=list(trajectory.info.get("opened_urls") or []),
                    observations=list(trajectory.info.get("observations") or []),
                    malformed_calls=int(trajectory.info.get("malformed_calls") or 0),
                    pages_by_url=self._pages,
                    messages=messages,
                    white_circle=self.white_circle,
                    environment_id=self.white_circle_environment_id or None,
                    region=self.white_circle_region,
                    token_budget=self.token_budget,
                    extra_call_penalty=0.0,
                    exact_facts=self.exact_facts,
                )
            except WhiteCircleError as exc:
                trajectory.info[EPISODE_INVALID_KEY] = True
                trajectory.info[EPISODE_INVALID_REASON_KEY] = str(exc)
                return EpisodeGrade(0.0)
            trajectory.info["reward_breakdown"] = {
                "correctness": breakdown.correctness,
                "citation": breakdown.citation,
                "frugality": breakdown.frugality,
                "wc_flagged": float(bool(breakdown.flags)),
            }
            return EpisodeGrade(breakdown.reward)

        def rollout_metrics(self, trajectory) -> dict[str, float]:
            metrics = super().rollout_metrics(trajectory)
            metrics["episode/opened_urls"] = float(len(trajectory.info.get("opened_urls") or []))
            metrics["episode/malformed_calls"] = float(trajectory.info.get("malformed_calls") or 0)
            metrics["episode/total_tokens"] = float(trajectory.info.get("total_tokens") or 0)
            rb = trajectory.info.get("reward_breakdown")
            if isinstance(rb, dict):
                metrics["episode/correctness"] = float(rb["correctness"])
                metrics["episode/citation"] = float(rb["citation"])
                metrics["episode/frugality"] = float(rb["frugality"])
                metrics["episode/wc_flagged"] = float(rb["wc_flagged"])
            return metrics

    DocsIndexEnvironment.__name__ = "DocsIndexEnvironment"
    DocsIndexEnvironment.__qualname__ = "DocsIndexEnvironment"
    _HALO_CLASS = DocsIndexEnvironment
    return DocsIndexEnvironment


def docs_index_factory(config: dict[str, Any]):
    """Registry factory. Halo forwards the whole environment config, including reward_terms."""
    return ensure_halo_environment()(**config)


def register_docs_environment() -> str:
    """Register docs_index in this process. Call it before the environmental GRPO script builds the env."""
    from halo.environments.registry import register_environment  # noqa: PLC0415

    register_environment(ENVIRONMENT_NAME, docs_index_factory, override=True)
    return ENVIRONMENT_NAME
