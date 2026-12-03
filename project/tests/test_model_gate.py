"""Model gate: malformed calls lose, missing headroom loses, smoke and overlap refuse a lock."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.envfile import WriterSettings  # noqa: E402
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.model_gate import apply_smoke, choose, judge_smoke_log, quota_plan, refuse_overlap  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402


def _load_script(name: str):
    path = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(
    model: str,
    *,
    quality: float,
    accuracy: float,
    abstention: float,
    tool_calls: float,
    tokens: float,
    malformed: int,
    parsed: int,
    total: int,
) -> dict:
    return {
        "model": model,
        "quality": quality,
        "accuracy": accuracy,
        "abstention_accuracy": abstention,
        "tool_calls": tool_calls,
        "total_tokens": tokens,
        "malformed_calls": malformed,
        "parsed_calls": parsed,
        "total_calls": total,
    }


class ModelGateTests(unittest.TestCase):
    def test_gate_sites_and_smoke_configs(self) -> None:
        matrix = load_matrix()
        slots = matrix.gate_slots()
        self.assertGreaterEqual(len(slots), 2)
        self.assertGreaterEqual(len({slot.domain for slot in slots}), 2)
        self.assertTrue(all(slot.split == "test" for slot in slots))
        self.assertEqual(matrix.gate_page_limit, 20)
        self.assertEqual(
            matrix.gate_quotas,
            {"exact_parameter": 7, "multi_hop": 6, "troubleshooting": 5, "abstention": 2},
        )
        plan = quota_plan(slots)
        totals: dict[str, int] = {}
        for slot, quotas in plan:
            self.assertEqual(slot.split, "test")
            for name, count in quotas.items():
                totals[name] = totals.get(name, 0) + count
        self.assertEqual(totals, matrix.gate_quotas)
        qwen3 = (ROOT / "project" / "configs" / "smoke-qwen3-4b.yaml").read_text(encoding="utf-8")
        qwen35 = (ROOT / "project" / "configs" / "smoke-qwen3.5-4b.yaml").read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3-4B-Instruct-2507", qwen3)
        self.assertIn('report_to: "none"', qwen3)
        self.assertIn("max_steps: 1", qwen3)
        self.assertIn("Qwen/Qwen3.5-4B", qwen35)
        self.assertNotIn("tensor_parallel_size", qwen35)
        self.assertIn("use_peft: true", qwen35)
        self.assertIn("max_steps: 1", qwen35)

    def test_malformed_calls_lose_to_a_lower_score(self) -> None:
        broken = _report(
            "Qwen/Qwen3-4B",
            quality=0.8,
            accuracy=0.4,
            abstention=0.4,
            tool_calls=4,
            tokens=500,
            malformed=3,
            parsed=1,
            total=4,
        )
        clean = _report(
            "Qwen/Qwen3.5-4B",
            quality=0.3,
            accuracy=0.4,
            abstention=0.4,
            tool_calls=4,
            tokens=500,
            malformed=0,
            parsed=4,
            total=4,
        )
        decision = choose([broken, clean])
        self.assertEqual(decision["winner"], "Qwen/Qwen3.5-4B")
        self.assertFalse(decision["locked"])

    def test_no_headroom_loses(self) -> None:
        saturated = _report(
            "Qwen/Qwen3-4B",
            quality=0.99,
            accuracy=0.99,
            abstention=0.99,
            tool_calls=1,
            tokens=20,
            malformed=0,
            parsed=2,
            total=2,
        )
        room = _report(
            "Qwen/Qwen3.5-4B",
            quality=0.35,
            accuracy=0.35,
            abstention=0.4,
            tool_calls=5,
            tokens=800,
            malformed=0,
            parsed=5,
            total=5,
        )
        decision = choose([saturated, room])
        self.assertEqual(decision["winner"], "Qwen/Qwen3.5-4B")
        neither = choose([saturated, {**saturated, "model": "Qwen/Qwen3.5-4B"}])
        self.assertIsNone(neither["winner"])

    def test_smoke_failure_does_not_lock_or_edit_submission(self) -> None:
        submission = (ROOT / "competition" / "submission.yaml").read_bytes()
        description = (ROOT / "competition" / "SUBMISSION.md").read_bytes()
        script_text = (ROOT / "project" / "scripts" / "run_model_gate.py").read_text(encoding="utf-8")
        self.assertNotIn("submission.yaml", script_text)
        self.assertNotIn("SUBMISSION.md", script_text)
        warning = judge_smoke_log("Hopper load-time warning: gated delta backward\n")
        self.assertFalse(warning["passed"])
        oom = judge_smoke_log("CUDA out of memory\n")
        self.assertEqual(oom["reason"], "out of memory")
        clean = _report(
            "Qwen/Qwen3-4B",
            quality=0.4,
            accuracy=0.4,
            abstention=0.4,
            tool_calls=4,
            tokens=400,
            malformed=0,
            parsed=4,
            total=4,
        )
        other = _report(
            "Qwen/Qwen3.5-4B",
            quality=0.2,
            accuracy=0.99,
            abstention=0.99,
            tool_calls=1,
            tokens=10,
            malformed=0,
            parsed=1,
            total=1,
        )
        decision = apply_smoke(choose([clean, other]), warning)
        self.assertEqual(decision["winner"], "Qwen/Qwen3-4B")
        self.assertFalse(decision["locked"])
        self.assertIsNone(decision["model"])
        script = _load_script("run_model_gate.py")
        with tempfile.TemporaryDirectory() as tmp:
            code = script.main(
                ["--seed", "0"],
                reports=[clean, other],
                smoke_log="CUDA out of memory\n",
                artifacts_root=Path(tmp),
            )
            written = json.loads((Path(tmp) / "model_gate" / "decision.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(written["locked"])
        self.assertIsNone(written["model"])
        self.assertEqual((ROOT / "competition" / "submission.yaml").read_bytes(), submission)
        self.assertEqual((ROOT / "competition" / "SUBMISSION.md").read_bytes(), description)

    def test_question_overlap_with_train_refuses_the_sample(self) -> None:
        question = "What is the documented default request timeout for this public API?"
        sample = [{"id": "sample01", "question": question, "split": "test"}]
        train = [{"id": "train0001", "question": question, "split": "train"}]
        refusal = refuse_overlap(sample, train)
        assert refusal is not None
        self.assertIsNone(refusal["winner"])
        self.assertFalse(refusal["locked"])
        self.assertIn("overlap", refusal["reason"])
        script = _load_script("run_model_gate.py")
        report = _report(
            "Qwen/Qwen3-4B",
            quality=0.4,
            accuracy=0.4,
            abstention=0.4,
            tool_calls=4,
            tokens=400,
            malformed=0,
            parsed=4,
            total=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            code = script.main(
                ["--seed", "0"],
                reports=[report],
                sample=sample,
                existing=train,
                smoke={"passed": True, "reason": "completed step"},
                artifacts_root=Path(tmp),
            )
            written = json.loads((Path(tmp) / "model_gate" / "decision.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertIsNone(written["winner"])
        self.assertFalse(written["locked"])

    def test_default_invocation_opens_no_socket(self) -> None:
        script = _load_script("run_model_gate.py")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            urllib.request, "urlopen", side_effect=AssertionError("network")
        ):
            code = script.main(["--seed", "0"], artifacts_root=Path(tmp))
        self.assertEqual(code, 1)

    def test_injected_collect_shortfall_does_not_lock(self) -> None:
        script = _load_script("run_model_gate.py")

        class CountingCrawl:
            def __init__(self) -> None:
                self.maps = 0
                self.scrapes = 0

            def map_url(self, url: str) -> tuple[list[str], int]:
                self.maps += 1
                return [url.rstrip("/") + "/limits"], 1

            def scrape_url(self, url: str) -> tuple[dict, int]:
                self.scrapes += 1
                text = (
                    f"# Limits\n\n"
                    f"The default request timeout is 30 seconds for the public API at {url} "
                    "and the client should retry with the documented limit.\n"
                )
                return {"status_code": 200, "markdown": text}, 1

            def search(self, query: str) -> tuple[dict, int, None]:
                raise AssertionError(query)

        class EmptyWriter:
            def __init__(self) -> None:
                self.calls = 0
                self.settings = WriterSettings(
                    base_url="https://writer.example/v1",
                    api_key="fixture",
                    model="fixture",
                )

            def complete(self, messages: list[dict[str, str]]) -> str:
                del messages
                self.calls += 1
                return "[]"

        crawl = CountingCrawl()
        writer = EmptyWriter()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            urllib.request, "urlopen", side_effect=AssertionError("network")
        ):
            root = Path(tmp)
            train = root / "dataset" / "train.jsonl"
            train.parent.mkdir(parents=True)
            train.write_text("", encoding="utf-8")
            before = train.read_bytes()
            code = script.main(
                ["--seed", "0"],
                artifacts_root=root,
                raw_root=root / "raw",
                client=crawl,
                writer=writer,
            )
            written = json.loads((root / "model_gate" / "decision.json").read_text(encoding="utf-8"))
            self.assertFalse((root / "model_gate" / "sample.jsonl").exists())
            self.assertEqual(train.read_bytes(), before)
        self.assertEqual(code, 1)
        self.assertGreaterEqual(crawl.maps, 2)
        self.assertGreaterEqual(crawl.scrapes, 2)
        self.assertEqual(writer.calls, 2)
        self.assertFalse(written["locked"])
        self.assertIsNone(written["model"])
        self.assertEqual(written["reason"], "gate sample shortfall")

    def test_existing_sample_scores_offline_and_stays_unlocked(self) -> None:
        script = _load_script("run_model_gate.py")
        question = "What is the documented default request timeout for this public API?"
        url = "https://docs.example.com/limits"
        row = {
            "id": "gate0001abcd",
            "domain": "llm-inference",
            "site": "tgi",
            "split": "test",
            "question_type": "exact_parameter",
            "question": question,
            "answer": "30 seconds",
            "required_facts": ["30 seconds"],
            "gold_urls": [url],
            "gold_quotes": [
                {
                    "url": url,
                    "quote": "The default request timeout is 30 seconds for the public API.",
                }
            ],
            "is_answerable": True,
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            urllib.request, "urlopen", side_effect=AssertionError("network")
        ):
            root = Path(tmp)
            gate = root / "model_gate"
            gate.mkdir()
            (gate / "sample.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            build_index(
                [
                    {
                        "url": url,
                        "markdown": (
                            "# Limits\n\n"
                            "The default request timeout is 30 seconds for the public API.\n"
                        ),
                    }
                ],
                gate / "index",
            )
            code = script.main(["--seed", "0"], artifacts_root=root)
            written = json.loads((gate / "decision.json").read_text(encoding="utf-8"))
            reports = list(gate.glob("Qwen__*-seed0.json"))
        self.assertEqual(code, 1)
        self.assertFalse(written["locked"])
        self.assertIsNone(written["winner"])
        self.assertEqual(len(reports), 2)


if __name__ == "__main__":
    unittest.main()
