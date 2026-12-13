"""Regression tests for clean-checkout ft-hf training reproducibility."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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
                    "--no-white-circle",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["track"], "ft-hf")
            self.assertEqual(payload["base_revision"], "cdbee75f17c01a7cc42f958dc650907174af0554")

    def test_managed_rollouts_use_halo_images_and_the_selected_qwen_adapter(self) -> None:
        spec = reproduce_training.TRACKS["ft-hf"]
        env = {"WHITECIRCLE_API_KEY": "dummy-key-value", "WHITECIRCLE_ENVIRONMENT_ID": "dummy-env-value"}
        with tempfile.TemporaryDirectory() as tmp:
            plan = reproduce_training.build_plan(spec, work_dir=Path(tmp), env=env)
            sft, grpo = reproduce_training.render_resolved_configs(spec, plan)
            train = yaml.safe_load(grpo.read_text())
            self.assertEqual(yaml.safe_load(sft.read_text())["save_steps"], 100)
            self.assertEqual(train["save_steps"], 25)
            self.assertTrue(train["environment_kwargs"]["white_circle"])
            self.assertEqual(train["model_name_or_path"], plan["paths"]["sft_merged_dir"])
        for secret in env.values():
            self.assertNotIn(secret, json.dumps(plan))
        self.assertEqual(plan["dataset_revision"], "21630b28a8480b4e64c64f0cc2cd7273b8bb21b9")
        self.assertEqual(len(plan["expected_checksums"]), 5)
        stages = plan["stages"]
        server = stages["5_vllm_rollout_server"]
        image = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
        self.assertEqual(server[server.index(image) + 1], train["model_name_or_path"])
        self.assertEqual(server[server.index("--tool-call-parser") + 1], "hermes")
        self.assertIn("device=0", server)
        self.assertTrue(plan["paths"]["sft_selected_checkpoint"].endswith("/checkpoint-200"))
        self.assertTrue(plan["paths"]["grpo_selected_checkpoint"].endswith("/checkpoint-75"))
        for k in ("2_evidence_sft", "4_merge_sft_adapter", "6_environmental_grpo", "7_merge_grpo_adapter"):
            self.assertEqual(stages[k][:2], ["docker", "run"])
            self.assertIn("public.ecr.aws/whitecircle/halo:hopper-1.3.0", stages[k])
            self.assertIn("device=1", stages[k])
            self.assertIn("PYTHONPATH=/workspace:/workspace/project/src", stages[k])
            for key in env:
                self.assertEqual(key in stages[k], k == "6_environmental_grpo")

    def test_invalid_plans_fail_before_download_or_launch(self) -> None:
        spec = reproduce_training.TRACKS["ft-hf"]
        work = Path("/tmp/qwen-test")
        with self.assertRaisesRegex(ValueError, "different GPU"):
            reproduce_training.build_plan(spec, work_dir=work, trainer_gpu="0", no_white_circle=True)
        with self.assertRaisesRegex(ValueError, "external-vllm"):
            reproduce_training.build_plan(spec, work_dir=work, rollout_url="http://localhost:8123", no_white_circle=True)
        with self.assertRaisesRegex(ValueError, "commit SHA"):
            reproduce_training.build_plan(spec, work_dir=work, dataset_revision="main", no_white_circle=True)
        with self.assertRaisesRegex(reproduce_training.MissingCredentialsError, "WHITECIRCLE_ENVIRONMENT_ID"):
            reproduce_training.build_plan(spec, work_dir=work, env={"WHITECIRCLE_API_KEY": "dummy"})

    def test_local_training_inputs_are_checked_and_mounted_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp).resolve() / "inputs"
            data.mkdir()
            spec = reproduce_training.TRACKS["ft-hf"]
            plan = reproduce_training.build_plan(spec, work_dir=Path(tmp) / "run", data_dir=data, no_white_circle=True)
            for k in ("2_evidence_sft", "6_environmental_grpo"):
                self.assertIn(f"{data}:{plan['paths']['data_dir']}:ro", plan["stages"][k])
            rel = "train/index/train/bm25.json"
            (data / rel).parent.mkdir(parents=True)
            (data / rel).write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                reproduce_training.verify_dataset_and_index_checksums(data, {rel: plan["expected_checksums"][rel]})

    def test_wrong_rollout_model_stops_before_grpo(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = b'{"data":[{"id":"wrong-model"}]}'
        with self.assertRaisesRegex(reproduce_training.RolloutIdentityError, "wrong-model"):
            reproduce_training.verify_rollout_server(
                "http://localhost:8000", expected_model_id="sft-merged", urlopen=lambda *a, **kw: response
            )

    def test_managed_run_merges_selected_checkpoint_and_stops_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            adapter = work / "grpo/checkpoint-75/adapter_config.json"
            def training_step(cmd, **kwargs):
                if "project/scripts/train_grpo.py" in cmd:
                    adapter.parent.mkdir(parents=True)
                    adapter.write_text('{"base_model_name_or_path":"old-base"}')

            with (
                patch.object(reproduce_training, "verify_dataset_and_index_checksums"),
                patch.object(reproduce_training, "verify_rollout_server") as ready,
                patch.object(subprocess, "Popen") as server,
                patch.object(subprocess, "run", side_effect=training_step) as run,
            ):
                server.return_value.poll.return_value = None
                reproduce_training.main(["--track", "ft-hf", "--work-dir", tmp, "--data-dir", tmp, "--no-white-circle"])
            ready.assert_called_once_with("http://127.0.0.1:8000", expected_model_id=str(work / "sft-merged"))
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("--no-white-circle", commands[2])
            self.assertEqual(commands[3][:2], ["docker", "stop"])
            staged = Path(commands[4][commands[4].index("--adapter_dir") + 1])
            config = json.loads((staged / "adapter_config.json").read_text())
            self.assertEqual(config["base_model_name_or_path"], str(work / "sft-merged"))
            self.assertEqual(json.loads(adapter.read_text())["base_model_name_or_path"], "old-base")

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
