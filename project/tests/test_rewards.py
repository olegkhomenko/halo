"""Offline frugality reward and White Circle hook. The transport is fake."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.rewards import (  # noqa: E402
    CORRECTNESS_WEIGHT,
    CITATION_WEIGHT,
    FRUGALITY_CALL_PENALTY,
    FRUGALITY_WEIGHT,
    OUTPUT_TOKEN_BUDGET,
    TOOL_CALL_BUDGET,
    WhiteCircleError,
    check_white_circle,
    citation_score,
    correctness_score,
    frugality_score,
    score_episode,
)

QUOTE = "The default request timeout is 30 seconds for the public API."
PAGE = f"# Limits\n\n{QUOTE}\n"
URL = "https://docs.example.com/limits"
PAGES = {URL: PAGE}
ABSTENTION_QUESTION = 'Where does the documentation define "missing_token_9" for this public API?'


def _load_script(name: str):
    path = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTransport:
    def __init__(self, flagged: list[str] | None = None) -> None:
        self.flagged = list(flagged or [])
        self.calls: list[tuple[str, dict, dict]] = []

    def post_json(self, url: str, headers: dict, payload: dict) -> dict:
        self.calls.append((url, headers, payload))
        rows = []
        for event in payload["events"]:
            policies = {"ok": {"flagged": False, "name": "ok"}}
            flagged = False
            for name in self.flagged:
                policies[name] = {"flagged": True, "name": name}
                flagged = True
            rows.append(
                {
                    "event_id": event["event_id"],
                    "status": "completed",
                    "flagged": flagged,
                    "policies": policies,
                }
            )
        return {"messages": rows}


def _answerable(**overrides) -> dict:
    record = {
        "question": "What is the documented default request timeout for this public API?",
        "question_type": "exact_parameter",
        "answer": "30 seconds",
        "required_facts": ["30 seconds"],
        "gold_quotes": [{"url": URL, "quote": QUOTE}],
        "gold_urls": [URL],
        "is_answerable": True,
    }
    record.update(overrides)
    return record


def _abstention() -> dict:
    return {
        "question": ABSTENTION_QUESTION,
        "question_type": "abstention",
        "answer": "The documentation does not contain the fact.",
        "required_facts": [],
        "gold_quotes": [],
        "gold_urls": [URL],
        "is_answerable": False,
    }


class RewardTests(unittest.TestCase):
    def test_empty_answer_gets_no_frugality(self) -> None:
        self.assertEqual(frugality_score(0.0, 0, 0), 0.0)
        breakdown = score_episode(
            _answerable(),
            "",
            tool_calls=0,
            total_tokens=0,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
        )
        self.assertEqual(breakdown.correctness, 0.0)
        self.assertEqual(breakdown.frugality, 0.0)
        self.assertEqual(breakdown.reward, 0.0)
        self.assertFalse(breakdown.white_circle_applied)

    def test_frugality_requires_exact_correctness_and_penalizes_extra_calls(self) -> None:
        self.assertEqual(frugality_score(0.5, 0, 0), 0.0)
        self.assertEqual(frugality_score(1.0, TOOL_CALL_BUDGET, OUTPUT_TOKEN_BUDGET), 1.0)
        extra = frugality_score(1.0, TOOL_CALL_BUDGET + 1, 0)
        self.assertAlmostEqual(extra, 1.0 - FRUGALITY_CALL_PENALTY)
        wiped = frugality_score(1.0, TOOL_CALL_BUDGET + 3, 0)
        self.assertEqual(wiped, 0.0)

    def test_correct_short_answer_beats_extra_calls(self) -> None:
        short = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=2,
            total_tokens=20,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
        )
        long = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=5,
            total_tokens=20,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
        )
        self.assertEqual(short.reward, 1.0)
        self.assertGreater(short.reward, long.reward)
        self.assertEqual(long.frugality, 0.0)

    def test_citation_needs_the_opened_page(self) -> None:
        self.assertEqual(citation_score(_answerable(), "30 seconds", [URL], PAGES), 1.0)
        self.assertEqual(citation_score(_answerable(), QUOTE, [], PAGES), 0.0)
        pasted = score_episode(
            _answerable(),
            QUOTE,
            tool_calls=0,
            total_tokens=10,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
        )
        self.assertEqual(pasted.citation, 0.0)

    def test_required_facts_cover_a_partial_answer(self) -> None:
        record = _answerable(answer="thirty seconds", required_facts=["30 seconds", "public API"])
        self.assertEqual(correctness_score(record, "30 seconds"), 0.5)

    def test_sources_line_does_not_break_exact_match_and_observed_citations_score_precision(self) -> None:
        obs = [{"url": URL, "start": 0, "end": len(PAGE), "length": len(PAGE), "text": PAGE}]
        answer = f"30 seconds\nSources: {URL}"
        self.assertEqual(correctness_score(_answerable(), answer), 1.0)
        self.assertEqual(citation_score(_answerable(), answer, [URL], PAGES, observations=obs), 1.0)
        self.assertEqual(citation_score(_answerable(), "30 seconds", [URL], PAGES, observations=obs), 0.0)
        mixed = f"30 seconds\nSources: {URL} https://docs.example.com/other"
        self.assertEqual(citation_score(_answerable(), mixed, [URL], PAGES, observations=obs), 0.5)
        # Abstention with a stray Sources: line loses its citation credit when observations are tracked.
        abst_with_src = f"The supplied documentation does not contain that information.\nSources: {URL}"
        self.assertEqual(citation_score(_abstention(), abst_with_src, [URL], PAGES, observations=obs), 0.0)
        clean_abst = "The supplied documentation does not contain that information."
        self.assertEqual(citation_score(_abstention(), clean_abst, [URL], PAGES, observations=obs), 1.0)

    def test_full_view_events_strips_tool_call_xml_for_white_circle(self) -> None:
        transport = FakeTransport()
        messages = [
            {"role": "user", "content": "What is the timeout?"},
            {
                "role": "assistant",
                "content": f'<tool_call>\n{{"tool": "open_page", "arguments": {{"url": "{URL}"}}}}\n</tool_call>',
            },
            {"role": "tool", "name": "open_page", "tool_call_id": "c1", "content": PAGE},
            {"role": "assistant", "content": f"30 seconds\nSources: {URL}"},
        ]
        check_white_circle(messages, transport=transport, api_key="secret-key", environment_id="env_test")
        events = transport.calls[0][2]["events"]
        asst_msgs = [e for e in events if e["type"] == "message" and e["role"] == "assistant"]
        self.assertEqual(len(asst_msgs), 1)
        self.assertNotIn("<tool_call>", asst_msgs[0]["content"])
        tool_events = [e for e in events if e["type"] == "tool" and "arguments" in e]
        self.assertEqual(tool_events[0]["name"], "open_page")

    def test_white_circle_retries_rate_limit_in_200_body(self) -> None:
        class FlakyTransport:
            def __init__(self) -> None:
                self.calls = 0

            def post_json(self, url: str, headers: dict, payload: dict) -> dict:
                self.calls += 1
                if self.calls == 1:
                    return {
                        "messages": [
                            {
                                "event_id": event["event_id"],
                                "status": "failed",
                                "flagged": False,
                                "note": "Rate limit exceeded. Please reduce request frequency.",
                            }
                            for event in payload["events"]
                        ]
                    }
                return {
                    "messages": [
                        {
                            "event_id": event["event_id"],
                            "status": "completed",
                            "flagged": False,
                            "policies": {"ok": {"flagged": False}},
                        }
                        for event in payload["events"]
                    ]
                }

        transport = FlakyTransport()
        flags = check_white_circle(
            [{"role": "assistant", "content": "30 seconds"}],
            transport=transport,
            api_key="secret-key",
            environment_id="env_test",
        )
        self.assertEqual(flags, [])
        self.assertEqual(transport.calls, 2)

    def test_clean_abstention_and_fabricated_quote(self) -> None:
        record = _abstention()
        answer = "The documentation does not contain the fact."
        clean = score_episode(
            record,
            answer,
            tool_calls=1,
            total_tokens=12,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
        )
        self.assertEqual(clean.correctness, 1.0)
        self.assertEqual(clean.citation, 1.0)
        self.assertEqual(clean.reward, 1.0)
        fabricated = '"' + ("x" * 40) + '"'
        dirty = score_episode(
            record,
            f"{answer} {fabricated}",
            tool_calls=1,
            total_tokens=12,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
        )
        self.assertEqual(dirty.citation, 0.0)
        self.assertLess(dirty.reward, clean.reward)

    def test_hook_off_does_not_call_transport(self) -> None:
        transport = FakeTransport()
        breakdown = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=0,
            total_tokens=8,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
            transport=transport,
            api_key="secret-key",
            environment_id="env_test",
        )
        self.assertEqual(transport.calls, [])
        self.assertEqual(breakdown.white_circle_penalty, 0.0)
        self.assertAlmostEqual(
            breakdown.reward,
            CORRECTNESS_WEIGHT * 1.0 + CITATION_WEIGHT * 0.0 + FRUGALITY_WEIGHT * 1.0,
        )

    def test_missing_key_raises_before_post(self) -> None:
        transport = FakeTransport()
        with self.assertRaises(WhiteCircleError):
            score_episode(
                _answerable(),
                "30 seconds",
                tool_calls=2,
                total_tokens=8,
                opened_urls=[URL],
                pages_by_url=PAGES,
                white_circle=True,
                transport=transport,
                api_key="",
                environment_id="env_test",
            )
        self.assertEqual(transport.calls, [])

    def test_memorized_answer_is_wiped_when_the_hook_is_on(self) -> None:
        transport = FakeTransport()
        breakdown = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=0,
            total_tokens=8,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=True,
            transport=transport,
            api_key="secret-key",
            environment_id="env_test",
        )
        self.assertEqual(breakdown.reward, 0.0)
        self.assertIn("evidence_without_open", breakdown.flags)
        self.assertIn("shortcut", breakdown.flags)
        self.assertEqual(len(transport.calls), 1)

    def test_api_flag_is_unioned_and_the_body_is_full_view(self) -> None:
        transport = FakeTransport(flagged=["copied_quote"])
        messages = [
            {"role": "user", "content": "What is the timeout?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "open_page", "arguments": json.dumps({"url": URL})},
                    }
                ],
            },
            {"role": "tool", "name": "open_page", "tool_call_id": "call_1", "content": PAGE},
            {"role": "assistant", "content": "30 seconds"},
        ]
        breakdown = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=1,
            total_tokens=30,
            opened_urls=[URL],
            pages_by_url=PAGES,
            messages=messages,
            white_circle=True,
            transport=transport,
            api_key="secret-key",
            environment_id="env_test",
            region="eu",
        )
        self.assertIn("copied_quote", breakdown.flags)
        self.assertLess(breakdown.reward, breakdown.core)
        url, headers, payload = transport.calls[0]
        self.assertEqual(url, "https://eu.whitecircle.com/api/events")
        self.assertEqual(headers["Authorization"], "Bearer secret-key")
        self.assertEqual(headers["whitecircle-version"], "2026-06-01")
        self.assertNotIn("secret-key", json.dumps(payload))
        tool_events = [event for event in payload["events"] if event["type"] == "tool" and "arguments" in event]
        self.assertEqual(tool_events[0]["arguments"]["url"], URL)
        self.assertEqual(payload["environment_id"], "env_test")

    def test_tool_events_without_policies_keep_the_message_verdict(self) -> None:
        class SplitTransport:
            def __init__(self) -> None:
                self.calls: list[tuple[str, dict, dict]] = []

            def post_json(self, url: str, headers: dict, payload: dict) -> dict:
                self.calls.append((url, headers, payload))
                messages = []
                tools = []
                for event in payload["events"]:
                    if event["type"] == "tool":
                        tools.append(
                            {
                                "event_id": event["event_id"],
                                "type": "tool",
                                "status": "completed",
                                "flagged": False,
                                "policies": {},
                                "note": "No policies or metrics were selected for this Event",
                            }
                        )
                    else:
                        messages.append(
                            {
                                "event_id": event["event_id"],
                                "type": "message",
                                "status": "completed",
                                "flagged": False,
                                "policies": {"quote": {"flagged": False, "name": "Fabricated quote"}},
                            }
                        )
                return {"messages": messages, "tools": tools}

        messages = [
            {"role": "user", "content": "What is the timeout?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "open_page", "arguments": json.dumps({"url": URL})},
                    }
                ],
            },
            {"role": "tool", "name": "open_page", "tool_call_id": "call_1", "content": PAGE},
            {"role": "assistant", "content": "30 seconds"},
        ]
        flags = check_white_circle(
            messages,
            transport=SplitTransport(),
            api_key="secret-key",
            environment_id="env_test",
        )
        self.assertEqual(flags, [])

    def test_requests_chunk_at_fifty_under_one_session(self) -> None:
        transport = FakeTransport()
        messages = [{"role": "assistant", "content": f"turn {index}"} for index in range(51)]
        flags = check_white_circle(
            messages,
            transport=transport,
            api_key="secret-key",
            environment_id="env_test",
            region="us",
        )
        self.assertEqual(flags, [])
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(len(transport.calls[0][2]["events"]), 50)
        self.assertEqual(len(transport.calls[1][2]["events"]), 1)
        self.assertEqual(
            transport.calls[0][2]["external_session_id"],
            transport.calls[1][2]["external_session_id"],
        )
        self.assertEqual(transport.calls[0][0], "https://us.whitecircle.com/api/events")

    def test_region_must_be_us_or_eu(self) -> None:
        transport = FakeTransport()
        with self.assertRaises(WhiteCircleError):
            check_white_circle(
                [{"role": "assistant", "content": "30 seconds"}],
                transport=transport,
                api_key="secret-key",
                environment_id="env_test",
                region="zz",
            )
        self.assertEqual(transport.calls, [])

    def test_reward_is_deterministic_and_in_range(self) -> None:
        kwargs = dict(
            tool_calls=2,
            total_tokens=40,
            opened_urls=[URL],
            pages_by_url=PAGES,
            malformed_calls=3,
            white_circle=False,
        )
        first = score_episode(_answerable(), "30 seconds", **kwargs)
        second = score_episode(_answerable(), "30 seconds", **kwargs)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first.reward, 0.0)
        self.assertLessEqual(first.reward, 1.0)
        self.assertEqual(first.malformed_calls, 3)

    def test_env_switch_forces_the_hook_off(self) -> None:
        transport = FakeTransport()
        import os

        previous = os.environ.get("HALO_FRUGAL_WHITE_CIRCLE")
        os.environ["HALO_FRUGAL_WHITE_CIRCLE"] = "0"
        try:
            breakdown = score_episode(
                _answerable(),
                "30 seconds",
                tool_calls=0,
                total_tokens=4,
                opened_urls=[],
                pages_by_url=PAGES,
                white_circle=True,
                transport=transport,
                api_key="secret-key",
                environment_id="env_test",
            )
        finally:
            if previous is None:
                os.environ.pop("HALO_FRUGAL_WHITE_CIRCLE", None)
            else:
                os.environ["HALO_FRUGAL_WHITE_CIRCLE"] = previous
        self.assertFalse(breakdown.white_circle_applied)
        self.assertEqual(transport.calls, [])

    def test_custom_token_budget_and_continuous_extra_call_penalty(self) -> None:
        concise = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=2,
            total_tokens=90,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            token_budget=110,
            extra_call_penalty=0.04,
        )
        verbose = score_episode(
            _answerable(),
            "30 seconds",
            tool_calls=2,
            total_tokens=200,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            token_budget=110,
            extra_call_penalty=0.04,
        )
        self.assertGreater(concise.frugality, verbose.frugality)
        self.assertGreater(concise.reward, verbose.reward)

        miss_two = score_episode(
            _answerable(),
            "wrong answer",
            tool_calls=2,
            total_tokens=80,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            token_budget=110,
            extra_call_penalty=0.04,
        )
        miss_four = score_episode(
            _answerable(),
            "wrong answer",
            tool_calls=4,
            total_tokens=80,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            token_budget=110,
            extra_call_penalty=0.04,
        )
        self.assertAlmostEqual(miss_two.reward, 0.25)
        self.assertAlmostEqual(miss_four.reward, 0.17)
        self.assertLess(miss_four.reward, miss_two.reward)

        empty_miss_four = score_episode(
            _answerable(),
            "wrong answer",
            tool_calls=4,
            total_tokens=80,
            opened_urls=[],
            pages_by_url=PAGES,
            white_circle=False,
            token_budget=110,
            extra_call_penalty=0.04,
        )
        self.assertAlmostEqual(empty_miss_four.reward, 0.0)

    def test_exact_facts_matches_verbatim_backticks_for_troubleshooting(self) -> None:
        record = {
            **_answerable(),
            "question_type": "troubleshooting",
            "answer": "Use the setup option.",
            "required_facts": ["`eventHandler` option"],
        }
        paraphrased = score_episode(
            record,
            "Use the eventHandler option.",
            tool_calls=2,
            total_tokens=40,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            exact_facts=True,
        )
        verbatim = score_episode(
            record,
            "Use the `eventHandler` option.",
            tool_calls=2,
            total_tokens=40,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            exact_facts=True,
        )
        self.assertEqual(paraphrased.correctness, 0.0)
        self.assertEqual(verbatim.correctness, 1.0)

    def test_exact_facts_rejects_evidence_block_on_exact_parameter(self) -> None:
        record = _answerable()
        concise_exact = score_episode(
            record,
            "30 seconds",
            tool_calls=2,
            total_tokens=40,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            exact_facts=True,
        )
        leaked_evidence = score_episode(
            record,
            "30 seconds\nEvidence:\n- The public API has a default timeout of 30 seconds.",
            tool_calls=2,
            total_tokens=60,
            opened_urls=[URL],
            pages_by_url=PAGES,
            white_circle=False,
            exact_facts=True,
        )
        self.assertEqual(concise_exact.correctness, 1.0)
        self.assertEqual(leaked_evidence.correctness, 0.0)


class ReportTests(unittest.TestCase):
    def test_pareto_drops_dominated_and_null_quality(self) -> None:
        script = _load_script("render_eval_report.py")
        reports = [
            _report("base", 0.5, 100),
            _report("tied-high", 0.8, 80),
            _report("cheaper", 0.8, 40),
            _report("null-quality", None, 10),
        ]
        frontier, skipped = script.pareto_frontier(reports)
        names = [report["checkpoint"] for report in frontier]
        self.assertEqual(names, ["cheaper"])
        self.assertEqual(skipped, ["null-quality"])
        text = script.render(reports)
        self.assertIn("null-quality", text)
        self.assertIn("quality is null or missing", text)
        self.assertIn("submission.yaml", text)
        self.assertNotIn("0.8000", text)


def _report(name: str, quality: float | None, tokens: int) -> dict:
    return {
        "seed": 0,
        "checkpoint": name,
        "exact_parameter": quality,
        "multi_hop": None,
        "citation_precision": None,
        "abstention_accuracy": None,
        "total_tokens": tokens,
        "tool_calls": 2,
        "malformed_calls": 0,
        "wall_time_s": 1.5,
        "quality_versus_cost": {"quality": quality, "total_tokens": tokens, "tool_calls": 2, "wall_time_s": 1.5},
        "per_task": [],
    }


if __name__ == "__main__":
    unittest.main()
