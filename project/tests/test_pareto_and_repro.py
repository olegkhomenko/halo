"""Regression tests for Pareto reporting metrics and clean-checkout training reproducibility."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "project" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import reproduce_training  # noqa: E402
import run_modal_pareto_eval  # noqa: E402


class TestParetoSummary(unittest.TestCase):
    def test_summarize_pareto_report_extracts_supported_and_turn_limits_from_per_task(self) -> None:
        fake_report = {
            "exact_parameter": 0.25,
            "multi_hop": 0.50,
            "abstention_accuracy": 1.00,
            "citation_precision": 0.75,
            "troubleshooting": 0.50,
            "total_tokens": 1200,
            "tool_calls": 18,
            "malformed_calls": 0,
            "wall_time_s": 42.346,
            "per_task": [
                {"question_type": "exact_parameter", "supported_urls": ["https://a"], "budget_outcome": "answered"},
                {"question_type": "multi_hop", "supported_urls": ["https://b"], "budget_outcome": "completed"},
                {"question_type": "troubleshooting", "supported_urls": [], "budget_outcome": "turn_limit"},
                {"question_type": "abstention", "supported_urls": ["https://c"], "budget_outcome": "answered"},
                {"question_type": "multi_hop", "supported_urls": ["https://d"], "budget_outcome": "max_rounds"},
            ],
        }
        row = run_modal_pareto_eval.summarize_pareto_report(
            label="grpo_v2",
            budget=4,
            seed=0,
            hardware="NVIDIA H100 80GB HBM3",
            report=fake_report,
        )
        self.assertEqual(row["supported_answers"], 3)
        self.assertEqual(row["turn_limit_hits"], 2)
        self.assertEqual(row["tokens_per_supported"], 400.0)
        self.assertEqual(row["wall_time_s"], 42.35)
        self.assertAlmostEqual(row["sel3_mean"], (0.25 + 0.50 + 1.00) / 3.0, places=5)

    def test_summarize_pareto_report_handles_zero_supported(self) -> None:
        fake_report = {
            "exact_parameter": 0.0,
            "multi_hop": 0.0,
            "abstention_accuracy": 0.0,
            "citation_precision": 0.0,
            "troubleshooting": 0.0,
            "total_tokens": 500,
            "tool_calls": 6,
            "malformed_calls": 0,
            "wall_time_s": 10.0,
            "per_task": [
                {"question_type": "exact_parameter", "supported_urls": [], "budget_outcome": "turn_limit"},
            ],
        }
        row = run_modal_pareto_eval.summarize_pareto_report("base", 2, 0, "H100", fake_report)
        self.assertEqual(row["supported_answers"], 0)
        self.assertEqual(row["turn_limit_hits"], 1)
        self.assertIsNone(row["tokens_per_supported"])


class TestReproduceTraining(unittest.TestCase):
    def test_dry_run_plan_and_rendered_configs_have_no_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            for track in ("ft-mistral", "ft-hf"):
                spec = reproduce_training.TRACKS[track]
                plan = reproduce_training.build_plan(spec, work_dir=work / track, no_white_circle=True)
                self.assertEqual(plan["seed"], 42)
                self.assertEqual(len(plan["base_revision"]), 40)
                serialized = json.dumps(plan)
                self.assertNotIn("/private/tmp/halo-finalization", serialized)
                self.assertNotIn("/mnt/halo", serialized)
                self.assertNotIn("/outputs/", serialized)

                sft_cfg_path, grpo_cfg_path = reproduce_training.render_resolved_configs(spec, plan)
                sft_cfg = yaml.safe_load(sft_cfg_path.read_text(encoding="utf-8"))
                grpo_cfg = yaml.safe_load(grpo_cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(sft_cfg["model_revision"], spec.base_revision)
                self.assertEqual(sft_cfg["seed"], 42)
                self.assertEqual(grpo_cfg["seed"], 42)
                self.assertFalse(grpo_cfg["environment_kwargs"]["white_circle"])
                self.assertTrue(grpo_cfg["environment_kwargs"]["index_dir"].endswith("train/index/train"))

    def test_cli_dry_run_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "reproduce_training.py"),
                    "--track",
                    "ft-mistral",
                    "--work-dir",
                    tmp,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["track"], "ft-mistral")
            self.assertEqual(payload["base_revision"], "fb3313d27dd71163eb24636a1845883489b542f2")

    def test_modal_evidence_sft_dry_run_uses_passed_model_and_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conv = Path(tmp) / "conv.jsonl"
            conv.write_text('{"id":"1","messages":[],"tools":[]}\n', encoding="utf-8")
            receipt = Path(tmp) / "receipt.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_modal_evidence_sft.py"),
                    "--conversations",
                    str(conv),
                    "--recipe",
                    str(ROOT / "project/configs/sft-ministral3-8b-evidence-v1.yaml"),
                    "--run-id",
                    "test-run-1",
                    "--receipt",
                    str(receipt),
                    "--base-model-id",
                    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                    "--base-revision",
                    "fb3313d27dd71163eb24636a1845883489b542f2",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["base_model"]["id"], "mistralai/Ministral-3-8B-Instruct-2512-BF16")
            self.assertEqual(payload["base_model"]["revision"], "fb3313d27dd71163eb24636a1845883489b542f2")
            self.assertEqual(payload["training_seed"], 42)
            self.assertTrue(payload["checkpoint"].endswith("/checkpoint-390"))


if __name__ == "__main__":
    unittest.main()
