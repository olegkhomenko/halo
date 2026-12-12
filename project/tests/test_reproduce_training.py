"""Regression tests for clean-checkout ft-hf training reproducibility."""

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


class TestReproduceTrainingQwen(unittest.TestCase):
    def test_ft_hf_plan_and_rendered_configs_have_no_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            spec = reproduce_training.TRACKS["ft-hf"]
            plan = reproduce_training.build_plan(spec, work_dir=work, no_white_circle=True)
            self.assertEqual(plan["seed"], 42)
            self.assertEqual(plan["base_revision"], "cdbee75f17c01a7cc42f958dc650907174af0554")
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
                    "ft-hf",
                    "--work-dir",
                    tmp,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["track"], "ft-hf")
            self.assertEqual(payload["base_revision"], "cdbee75f17c01a7cc42f958dc650907174af0554")

    def test_modal_evidence_sft_dry_run_reports_max_steps_and_seed(self) -> None:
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
                    str(ROOT / "project/configs/sft-qwen3-4b-evidence-v4.yaml"),
                    "--run-id",
                    "test-qwen-1",
                    "--receipt",
                    str(receipt),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["training_seed"], 42)
            self.assertTrue(payload["checkpoint"].endswith("/checkpoint-300"))


if __name__ == "__main__":
    unittest.main()
