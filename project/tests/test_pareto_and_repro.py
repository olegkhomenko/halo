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
    PINNED_DATASET_REV = "a" * 40

    def test_docker_commands_preserve_halo_imports_and_use_the_image_entrypoint(self) -> None:
        for track in ("ft-mistral", "ft-hf"):
            with self.subTest(track=track), tempfile.TemporaryDirectory() as tmp:
                plan = reproduce_training.build_plan(
                    reproduce_training.TRACKS[track], work_dir=Path(tmp), no_white_circle=True
                )
                stages = plan["stages"]
                command = stages["5_vllm_rollout_server"]
                args = command[command.index(plan["containers"]["vllm_image"]) + 1 :]
                # Dockerfile.vllm sets ENTRYPOINT ["vllm", "serve"].
                self.assertEqual(args[0], plan["paths"]["sft_merged_dir"])
                self.assertIn("--weight-transfer-config", args)
                for stage in ("2_evidence_sft", "4_merge_sft_adapter", "6_environmental_grpo", "7_merge_grpo_adapter"):
                    self.assertIn("PYTHONPATH=/workspace:/workspace/project/src", stages[stage])

    def test_dry_run_plan_and_rendered_configs_have_no_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "run"
            for track in ("ft-mistral", "ft-hf"):
                spec = reproduce_training.TRACKS[track]
                plan = reproduce_training.build_plan(
                    spec,
                    work_dir=work / track,
                    dataset_revision=self.PINNED_DATASET_REV,
                    no_white_circle=True,
                    env={},
                )
                self.assertEqual(plan["pipeline_version"], "v2")
                self.assertEqual(plan["scoring_path"], "legacy_v2_docs_index")
                self.assertEqual(plan["seed"], 42)
                self.assertEqual(plan["dataset_revision"], self.PINNED_DATASET_REV)
                self.assertEqual(len(plan["base_revision"]), 40)
                self.assertTrue(plan["containers"]["separate_containers"])
                self.assertTrue(plan["rollout_verification"]["enforced_for_managed_and_external"])
                for idx_rel in reproduce_training.TRAIN_INDEX_CHECKSUMS:
                    self.assertIn(idx_rel, plan["expected_checksums"])
                self.assertEqual(
                    plan["containers"]["vllm_image"],
                    "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
                )
                self.assertEqual(
                    plan["containers"]["trainer_image"],
                    "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
                )
                self.assertEqual(
                    plan["white_circle"]["canonical_env_vars"],
                    ["WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"],
                )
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

    def test_live_white_circle_fails_early_when_canonical_credentials_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = reproduce_training.TRACKS["ft-mistral"]
            # Wrong non-canonical env var name must still fail early
            with self.assertRaises(reproduce_training.MissingCredentialsError) as ctx:
                reproduce_training.build_plan(
                    spec,
                    work_dir=Path(tmp),
                    dataset_revision=self.PINNED_DATASET_REV,
                    no_white_circle=False,
                    env={"WHITE_CIRCLE_API_KEY": "wrong-var-name"},
                )
            msg = str(ctx.exception)
            self.assertIn("WHITECIRCLE_API_KEY", msg)
            self.assertIn("WHITECIRCLE_ENVIRONMENT_ID", msg)

            # Live mode succeeds and stays sanitized when both canonical vars exist
            plan = reproduce_training.build_plan(
                spec,
                work_dir=Path(tmp),
                dataset_revision=self.PINNED_DATASET_REV,
                no_white_circle=False,
                env={
                    "WHITECIRCLE_API_KEY": "wc_secret_do_not_echo",
                    "WHITECIRCLE_ENVIRONMENT_ID": "env_secret_do_not_echo",
                },
            )
            self.assertTrue(plan["white_circle_enabled"])
            self.assertEqual(
                plan["white_circle"]["credentials_present"],
                {"WHITECIRCLE_API_KEY": True, "WHITECIRCLE_ENVIRONMENT_ID": True},
            )
            serialized = json.dumps(plan)
            self.assertNotIn("wc_secret_do_not_echo", serialized)
            self.assertNotIn("env_secret_do_not_echo", serialized)
            self.assertIn("WHITECIRCLE_API_KEY", plan["stages"]["6_environmental_grpo"])
            self.assertIn("WHITECIRCLE_ENVIRONMENT_ID", plan["stages"]["6_environmental_grpo"])

    def test_documented_v2_command_uses_pinned_immutable_revision_and_hides_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean_env = {"PATH": "/usr/bin:/bin"}
            fail_proc = subprocess.run(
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
                env=clean_env,
                check=False,
            )
            self.assertEqual(fail_proc.returncode, 2)
            self.assertIn("WHITECIRCLE_API_KEY", fail_proc.stderr)
            self.assertIn("WHITECIRCLE_ENVIRONMENT_ID", fail_proc.stderr)

            # Exact documented command shape (no --dataset-revision) with dummy credentials
            live_env = {
                "PATH": "/usr/bin:/bin",
                "WHITECIRCLE_API_KEY": "dummy-wc-key-never-echo",
                "WHITECIRCLE_ENVIRONMENT_ID": "dummy-wc-env-never-echo",
            }
            doc_proc = subprocess.run(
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
                env=live_env,
                check=True,
            )
            self.assertNotIn("dummy-wc-key-never-echo", doc_proc.stdout + doc_proc.stderr)
            self.assertNotIn("dummy-wc-env-never-echo", doc_proc.stdout + doc_proc.stderr)
            doc_payload = json.loads(doc_proc.stdout)
            self.assertEqual(doc_payload["track"], "ft-mistral")
            self.assertEqual(
                doc_payload["dataset_revision"],
                reproduce_training.DEFAULT_DATASET_REVISION,
            )
            self.assertEqual(len(doc_payload["dataset_revision"]), 40)
            self.assertEqual(len(doc_payload["expected_checksums"]), 5)
            self.assertTrue(doc_payload["white_circle_enabled"])

            # Explicit --no-white-circle dry run with explicit revision override
            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "reproduce_training.py"),
                    "--track",
                    "ft-mistral",
                    "--work-dir",
                    tmp,
                    "--dataset-revision",
                    self.PINNED_DATASET_REV,
                    "--no-white-circle",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=clean_env,
                check=True,
            )
            payload = json.loads(ok_proc.stdout)
            self.assertEqual(payload["track"], "ft-mistral")
            self.assertEqual(payload["base_revision"], "fb3313d27dd71163eb24636a1845883489b542f2")
            self.assertEqual(payload["dataset_revision"], self.PINNED_DATASET_REV)
            self.assertFalse(payload["white_circle_enabled"])

    def test_v2_rejects_floating_dataset_revisions_and_verifies_index_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = reproduce_training.TRACKS["ft-mistral"]
            # Floating ref, empty string, or malformed SHA is refused even with default pinned SHA
            for bad_rev in ("", "main", "short123", "HEAD"):
                with self.assertRaises(ValueError):
                    reproduce_training.build_plan(
                        spec, work_dir=Path(tmp), dataset_revision=bad_rev, no_white_circle=True, env={}
                    )

            # Missing training index files fail verification
            with self.assertRaises(FileNotFoundError):
                reproduce_training.verify_dataset_and_index_checksums(
                    Path(tmp), reproduce_training.TRAIN_INDEX_CHECKSUMS
                )

    def test_v2_external_data_dir_mounts_readonly_and_rejects_unsupported_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext = Path(tmp) / "ext-data"
            ext.mkdir()
            spec = reproduce_training.TRACKS["ft-mistral"]
            plan = reproduce_training.build_plan(
                spec,
                work_dir=Path(tmp) / "work",
                data_dir=ext,
                no_white_circle=True,
                env={},
                require_data_dir_exists=True,
            )
            expected_mount = f"{ext.resolve()}:/v2-data:ro"
            self.assertEqual(plan["external_data_mount"], expected_mount)
            self.assertIn(expected_mount, plan["stages"]["2_evidence_sft"])
            self.assertIn(expected_mount, plan["stages"]["6_environmental_grpo"])
            self.assertTrue(plan["paths"]["sft_dataset"].startswith("/v2-data/"))
            self.assertEqual(plan["paths"]["train_index_dir"], "/v2-data/train/index/train")

            # Reject symlinks, colon paths, and reserved mount targets
            link = Path(tmp) / "symlink-data"
            link.symlink_to(ext)
            with self.assertRaises(reproduce_training.UnsupportedDataPathError):
                reproduce_training.validate_external_data_dir(link)
            with self.assertRaises(reproduce_training.UnsupportedDataPathError):
                reproduce_training.validate_external_data_dir(Path("/tmp/bad:colon"))
            with self.assertRaises(reproduce_training.UnsupportedDataPathError):
                reproduce_training.validate_external_data_dir(Path("/workspace"))

    def test_v2_rollout_readiness_and_served_model_identity_check(self) -> None:
        class _FakeResp:
            def __init__(self, status: int, body: bytes) -> None:
                self.status = status
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def fake_ok(url: str, timeout: int = 5) -> _FakeResp:
            del timeout
            if url.endswith("/health"):
                return _FakeResp(200, b"ok")
            return _FakeResp(200, json.dumps({"data": [{"id": "/tmp/run/sft-merged"}]}).encode("utf-8"))

        served = reproduce_training.verify_rollout_server(
            "http://127.0.0.1:8000",
            expected_model_id="/tmp/run/sft-merged",
            timeout_s=5,
            poll_interval_s=0.01,
            urlopen=fake_ok,
        )
        self.assertEqual(served, ["/tmp/run/sft-merged"])

        def fake_wrong_model(url: str, timeout: int = 5) -> _FakeResp:
            del timeout
            if url.endswith("/health"):
                return _FakeResp(200, b"ok")
            return _FakeResp(200, json.dumps({"data": [{"id": "wrong/model"}]}).encode("utf-8"))

        with self.assertRaises(reproduce_training.RolloutIdentityError):
            reproduce_training.verify_rollout_server(
                "http://127.0.0.1:8000",
                expected_model_id="/tmp/run/sft-merged",
                timeout_s=5,
                poll_interval_s=0.01,
                urlopen=fake_wrong_model,
            )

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
