"""Eval command: repeatable, test-split only, offline, with citation and abstention scores."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.eval_agent import ModelTurn, ToolCall, normalize_call, page_passage, run_episode  # noqa: E402
from halo_frugal.eval_score import score_dataset  # noqa: E402
from halo_frugal.index_store import build_index  # noqa: E402

QUOTE = "The default request timeout is 30 seconds for the public API."
PAGE = f"# Limits\n\n{QUOTE}\n\nThe public API guide is the source for this limit.\n"
URL = "https://docs.example.com/limits"


def _load_script(name: str):
    path = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FixedClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 1.0
        return self.value


class Scripted:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = turns
        self.index = 0

    def __call__(self, messages, seed: int) -> ModelTurn:
        del messages, seed
        turn = self.turns[self.index]
        self.index += 1
        return turn


def _search_then_open(answer: str) -> list[ModelTurn]:
    search = normalize_call("search_docs", {"query": "timeout", "k": 1}, "search")
    opened = normalize_call("open_page", {"url": URL}, "open")
    return [
        ModelTurn(content="search", tool_calls=[search], tokens=4),
        ModelTurn(content="open", tool_calls=[opened], tokens=4),
        ModelTurn(content=answer, tokens=6),
    ]


def _records() -> list[dict]:
    return [
        {
            "id": "exact0001",
            "domain": "example",
            "site": "example",
            "split": "test",
            "question_type": "exact_parameter",
            "question": "What is the documented default request timeout for this public API?",
            "answer": "30 seconds",
            "required_facts": ["30 seconds"],
            "gold_urls": [URL],
            "gold_quotes": [{"url": URL, "quote": QUOTE}],
            "is_answerable": True,
        },
        {
            "id": "abstain01",
            "domain": "example",
            "site": "example",
            "split": "test",
            "question_type": "abstention",
            "question": 'Where does the documentation define "missing_token_9" for this public API?',
            "answer": "The documentation does not contain the fact.",
            "required_facts": [],
            "gold_urls": [URL],
            "gold_quotes": [],
            "is_answerable": False,
        },
    ]


class EpisodeHistoryTests(unittest.TestCase):
    def test_next_turn_sees_the_tool_call(self) -> None:
        seen: list[list[dict]] = []

        class Recording(Scripted):
            def __call__(self, messages, seed: int) -> ModelTurn:
                seen.append([dict(message) for message in messages])
                return super().__call__(messages, seed)

        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp)
            build_index([{"url": URL, "markdown": PAGE}], index)
            run_episode(
                index,
                "What is the documented default request timeout?",
                Recording(_search_then_open("30 seconds")),
                seed=0,
                clock=FixedClock(),
            )
        self.assertGreaterEqual(len(seen), 2)
        self.assertEqual(seen[1][2]["role"], "assistant")
        self.assertIn("search_docs", seen[1][2]["content"])
        self.assertEqual(seen[1][3]["role"], "tool")


class EvalTests(unittest.TestCase):
    def _layout(self, root: Path) -> tuple[Path, Path]:
        index = root / "index"
        build_index([{"url": URL, "markdown": PAGE}], index)
        rows = root / "test.jsonl"
        rows.write_text("".join(json.dumps(record) + "\n" for record in _records()), encoding="utf-8")
        return rows, index

    def test_deep_source_is_observable_and_opening_it_is_not_a_citation(self) -> None:
        record = _records()[0]
        padded = "# Setup\n" + "menu " * 1100 + QUOTE
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp)
            build_index([{"url": URL, "markdown": padded}], index)
            for answer, expected in (
                ("30 seconds", 0.0),
                (f"30 seconds\nSources: {URL}", 1.0),
                (f"30 seconds\nSources: {URL} https://example.com/unrelated", 0.5),
            ):
                output = run_episode(index, record["question"], Scripted(_search_then_open(answer)), seed=0).as_output()
                self.assertTrue(any(QUOTE in item["text"] for item in output["observations"]))
                result = score_dataset([record], {record["id"]: output}, {URL: padded}, seed=0, checkpoint="fixture")
                self.assertEqual(result["citation_precision"], expected)
                self.assertEqual(result["exact_parameter"], 1)
                self.assertEqual(result["metrics"]["abstention_accuracy"], {"value": None, "score_sum": 0, "denominator": 0})
                self.assertEqual(result["site_metrics"]["example"]["abstention_accuracy"]["denominator"], 0)
            # Opening an irrelevant range of the correct document does not expose its supporting quote.
            output["observations"] = [page_passage(URL, padded, "timeout", 0)]
            self.assertEqual(score_dataset([record], {record["id"]: output}, {URL: padded},
                                           seed=0, checkpoint="fixture")["citation_precision"], 0)
            deep = normalize_call("open_page", {"url": URL, "offset": padded.index(QUOTE)}, "x")
            self.assertEqual(page_passage(URL, padded, "timeout", deep.arguments["offset"])["text"], QUOTE)

    def test_release_scores_real_loader_and_refuses_tampered_inputs(self) -> None:
        script = _load_script("eval_model.py")
        sha = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index" / "test"
            build_index([{"url": URL, "markdown": PAGE}], index)
            rows = root / "test.jsonl"
            rows.write_text("".join(json.dumps(dict(row, site="adyen")) + "\n" for row in _records()))
            manifest = root / "manifest.json"
            files = [rows, *index.glob("*.json")]
            base = root / "snapshots" / sha
            base.mkdir(parents=True)
            (base / "config.json").write_text("{}")
            data = {"profile": "finalization", "base_model": {"id": "Qwen/fixture", "revision": sha},
                    "splits": {"test": {"sites": ["adyen"], "rows": 2}},
                    "files": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
            manifest.write_text(json.dumps(data))
            args = ["--release", str(manifest), "--split", "test", "--checkpoint", str(base),
                    "--output-dir", str(root / "out")]
            model = Scripted(_search_then_open("30 seconds") + _search_then_open("No answer"))
            with patch.object(script, "CheckpointCompleter") as loader, patch.dict("os.environ"):
                loader.return_value.side_effect = model
                loader.return_value.hardware.return_value = "fixture GPU"
                self.assertEqual(script.main(args), 0)
                loader.assert_called_once_with(str(base), base_checkpoint=str(base.resolve()), local_only=True)
                report = json.loads((root / "out" / f"test-{sha}-seed0.json").read_text())
                self.assertEqual(report["hardware"], "fixture GPU")
                self.assertEqual(report["input_digests"], data["files"])
                loader.reset_mock()
                self.assertEqual(script.main([*args, "--checkpoint", str(root / "wrong-snapshot")]), 1)
                data["profile"] = "validation-draft"
                manifest.write_text(json.dumps(data))
                self.assertEqual(script.main(args), 1)
                data["profile"] = "finalization"
                manifest.write_text(json.dumps(data))
                (index / "bm25.json").write_text("{}")
                self.assertEqual(script.main(args), 1)
                loader.assert_not_called()

    def test_repeat_runs_match_and_train_is_refused(self) -> None:
        script = _load_script("eval_model.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, index = self._layout(root)
            reports = []
            for _ in range(2):
                code = script.main(
                    ["--split", "test", "--rows", str(rows), "--index", str(index), "--checkpoint", "fixture", "--seed", "0"],
                    completer=Scripted(
                        _search_then_open("30 seconds")
                        + _search_then_open("The documentation does not contain the fact.")
                    ),
                    clock=FixedClock(),
                    report_dir=root / "eval",
                )
                self.assertEqual(code, 0)
                reports.append(json.loads((root / "eval" / "fixture-seed0.json").read_text(encoding="utf-8")))
            self.assertEqual(reports[0], reports[1])
            train = root / "train.jsonl"
            train.write_text(rows.read_text(encoding="utf-8").replace('"test"', '"train"'), encoding="utf-8")
            refused = script.main(
                ["--split", "train", "--rows", str(train), "--index", str(index), "--checkpoint", "fixture"],
                completer=Scripted([]),
                report_dir=root / "eval",
            )
            self.assertEqual(refused, 1)

    def test_eval_opens_no_socket(self) -> None:
        script = _load_script("eval_model.py")
        original = socket.socket

        def guarded(*args, **kwargs):
            raise AssertionError("eval opened a socket")

        socket.socket = guarded
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows, index = self._layout(root)
                code = script.main(
                    ["--split", "test", "--rows", str(rows), "--index", str(index), "--checkpoint", "fixture", "--seed", "1"],
                    completer=Scripted(_search_then_open("30 seconds") + _search_then_open(
                        "The documentation does not contain the fact."
                    )),
                    clock=FixedClock(),
                    report_dir=root,
                )
                self.assertEqual(code, 0)
                writer = script.main(
                    [
                        "--split", "test",
                        "--rows", str(rows),
                        "--index", str(index),
                        "--checkpoint", "fixture",
                        "--secondary-judge", "https://api.tokenfactory.nebius.com/v1",
                    ],
                    completer=Scripted([]),
                    report_dir=root,
                )
                self.assertEqual(writer, 1)
        finally:
            socket.socket = original

    def test_citation_precision_and_abstention_accuracy(self) -> None:
        records = _records()
        pages = {URL: PAGE}
        precise = score_dataset(
            records,
            {
                "exact0001": {
                    "answer": f"30 seconds\nSources: {URL}",
                    "observations": [page_passage(URL, PAGE, "timeout", 0)],
                    "total_tokens": 10, "tool_calls": 2, "wall_time_s": 0.1,
                },
                "abstain01": {
                    "answer": "The documentation does not contain the fact.",
                    "cited_urls": [],
                    "total_tokens": 8,
                    "tool_calls": 1,
                    "wall_time_s": 0.1,
                },
            },
            pages,
            seed=0,
            checkpoint="fixture",
        )
        self.assertEqual(precise["citation_precision"], 1.0)
        self.assertEqual(precise["abstention_accuracy"], 1.0)
        self.assertEqual(precise["exact_parameter"], 1.0)
        missed = score_dataset(
            records,
            {
                "exact0001": {"answer": "30 seconds", "cited_urls": [], "total_tokens": 10, "tool_calls": 0, "wall_time_s": 0.0},
                "abstain01": {
                    "answer": "The documentation does not contain missing_token_9.",
                    "cited_urls": [],
                    "total_tokens": 8,
                    "tool_calls": 0,
                    "wall_time_s": 0.0,
                },
            },
            pages,
            seed=0,
            checkpoint="fixture",
        )
        self.assertEqual(missed["citation_precision"], 0.0)
        self.assertEqual(missed["abstention_accuracy"], 0.0)
        malformed = normalize_call("frobnicate", {"query": "x"}, "raw")
        self.assertFalse(malformed.parsed)
        self.assertIsInstance(malformed, ToolCall)


if __name__ == "__main__":
    unittest.main()
