"""End-to-end clean-checkout training reproduction for Halo-Frugal (`ft-mistral` and `ft-hf`).

Orchestrates all 7 pipeline stages inside the public Halo 1.3.0 Docker image using only public
base models (pinned by commit SHA) and the dataset package (`okkkk3/halo-frugal-open-docs`),
writing all intermediate artifacts and checkpoints outside the repository tree:

  1. Download & SHA-256 verify exact SFT conversations, GRPO prompts, and training BM25 index.
  2. Run Stage-1 Evidence SFT (`scripts/training/sft.py`, `seed=42`, pinned base revision).
  3. Select the validated SFT checkpoint (`checkpoint-130` for ft-mistral, `checkpoint-200` for ft-hf).
  4. Merge the Stage-1 LoRA adapter into `bfloat16` (`scripts/after_training/merge_peft_adapters.py`).
  5. Start (or connect to) the vLLM rollout server with Halo 1.3.0 NCCL weight-sync flags.
  6. Run Stage-2 Environmental GRPO (`project/scripts/train_grpo.py`, `seed=42`, live White Circle
     verification when `WHITE_CIRCLE_API_KEY` is set or `--no-white-circle` otherwise).
  7. Merge the validated GRPO checkpoint (`checkpoint-50` for ft-mistral, `checkpoint-75` for ft-hf)
     onto Stage-1 merged weights into standalone `bfloat16`.

Usage (inside public Halo 1.3.0 image on a 2-GPU H200/H100 node, or `--dry-run` offline):
  python project/scripts/reproduce_training.py --track ft-mistral --work-dir /tmp/halo-frugal-train-mistral
  python project/scripts/reproduce_training.py --track ft-hf --work-dir /tmp/halo-frugal-train-qwen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_REPO = "okkkk3/halo-frugal-open-docs"


@dataclass(frozen=True)
class TrackSpec:
    track: str
    base_model_id: str
    base_revision: str
    sft_recipe: str
    sft_dataset_rel: str
    sft_dataset_sha256: str
    sft_selected_checkpoint: str
    grpo_recipe: str
    grpo_dataset_rel: str
    grpo_dataset_sha256: str
    grpo_selected_checkpoint: str
    vllm_tool_parser: str
    vllm_extra_args: tuple[str, ...]
    seed: int = 42


TRACKS: dict[str, TrackSpec] = {
    "ft-mistral": TrackSpec(
        track="ft-mistral",
        base_model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        base_revision="fb3313d27dd71163eb24636a1845883489b542f2",
        sft_recipe="project/configs/sft-ministral3-8b-evidence-v1.yaml",
        sft_dataset_rel="train/ministral3_sft_v1.jsonl",
        sft_dataset_sha256="a6c3e4af222a47d0ed76ab1767655cc9f80ac6373904fda07194387d867a86af",
        sft_selected_checkpoint="checkpoint-130",
        grpo_recipe="project/configs/grpo-ministral3-8b-v2.yaml",
        grpo_dataset_rel="train/train_scaled_v5.jsonl",
        grpo_dataset_sha256="1ca8d67afb946758a21192ac6f7a6e51e757a54845a70d9073ac6c34a5fb8b81",
        grpo_selected_checkpoint="checkpoint-50",
        vllm_tool_parser="mistral",
        vllm_extra_args=("--max-model-len", "16384"),
        seed=42,
    ),
    "ft-hf": TrackSpec(
        track="ft-hf",
        base_model_id="Qwen/Qwen3-4B-Instruct-2507",
        base_revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        sft_recipe="project/configs/sft-qwen3-4b-evidence-v4.yaml",
        sft_dataset_rel="train/evidence_sft_v4.jsonl",
        sft_dataset_sha256="8c546f19298185f43fa3a77af9b2cb796a396aa39515f5dfaa5c70079791c46a",
        sft_selected_checkpoint="checkpoint-200",
        grpo_recipe="project/configs/grpo-qwen3-4b-v5.yaml",
        grpo_dataset_rel="train/train_scaled.jsonl",
        grpo_dataset_sha256="92573e4f902b715c7dd88deac4788de55391a4f9bc242d19a75bc6aa767cbf03",
        grpo_selected_checkpoint="checkpoint-75",
        vllm_tool_parser="hermes",
        vllm_extra_args=(),
        seed=42,
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_plan(
    spec: TrackSpec,
    *,
    work_dir: Path,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    rollout_url: str = "http://127.0.0.1:8000",
    no_white_circle: bool = False,
) -> dict[str, Any]:
    """Build the full deterministic 7-stage execution plan rooted outside the repository tree."""
    data_dir = work_dir / "data"
    sft_out = work_dir / "sft"
    sft_cfg = work_dir / "configs" / "sft.resolved.yaml"
    sft_ckpt = sft_out / spec.sft_selected_checkpoint
    sft_merged = work_dir / "sft-merged"
    grpo_out = work_dir / "grpo"
    grpo_cfg = work_dir / "configs" / "grpo.resolved.yaml"
    grpo_ckpt = grpo_out / spec.grpo_selected_checkpoint
    final_merged = work_dir / "final-merged"

    vllm_cmd = [
        "vllm",
        "serve",
        str(sft_merged),
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        spec.vllm_tool_parser,
        "--moe-backend",
        "triton",
        *spec.vllm_extra_args,
    ]
    grpo_cmd = [sys.executable, "project/scripts/train_grpo.py", str(grpo_cfg)]
    if no_white_circle:
        grpo_cmd.append("--no-white-circle")

    return {
        "track": spec.track,
        "base_model_id": spec.base_model_id,
        "base_revision": spec.base_revision,
        "seed": spec.seed,
        "dataset_repo": dataset_repo,
        "work_dir": str(work_dir),
        "expected_checksums": {
            spec.sft_dataset_rel: spec.sft_dataset_sha256,
            spec.grpo_dataset_rel: spec.grpo_dataset_sha256,
        },
        "paths": {
            "data_dir": str(data_dir),
            "sft_dataset": str(data_dir / spec.sft_dataset_rel),
            "grpo_dataset": str(data_dir / spec.grpo_dataset_rel),
            "train_index_dir": str(data_dir / "train/index/train"),
            "sft_config": str(sft_cfg),
            "sft_output_dir": str(sft_out),
            "sft_selected_checkpoint": str(sft_ckpt),
            "sft_merged_dir": str(sft_merged),
            "grpo_config": str(grpo_cfg),
            "grpo_output_dir": str(grpo_out),
            "grpo_selected_checkpoint": str(grpo_ckpt),
            "final_merged_dir": str(final_merged),
        },
        "stages": {
            "1_download_dataset": f"snapshot_download({dataset_repo}, allow_patterns=['train/*']) -> {data_dir}",
            "2_evidence_sft": [sys.executable, "scripts/training/sft.py", str(sft_cfg)],
            "3_select_sft_checkpoint": spec.sft_selected_checkpoint,
            "4_merge_sft_adapter": [
                sys.executable,
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(sft_ckpt),
                "--base_revision",
                spec.base_revision,
                "--output_dir",
                str(sft_merged),
                "--dtype",
                "bfloat16",
                "--device_map",
                "auto",
            ],
            "5_vllm_rollout_server": vllm_cmd,
            "6_environmental_grpo": grpo_cmd,
            "7_merge_grpo_adapter": [
                sys.executable,
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(grpo_ckpt),
                "--output_dir",
                str(final_merged),
                "--dtype",
                "bfloat16",
                "--device_map",
                "auto",
            ],
        },
        "rollout_url": rollout_url,
        "white_circle_enabled": not no_white_circle,
    }


def render_resolved_configs(spec: TrackSpec, plan: dict[str, Any]) -> tuple[Path, Path]:
    """Write self-contained SFT and GRPO YAML configs with pinned revision, seed, and work_dir paths."""
    import yaml  # noqa: PLC0415

    paths = plan["paths"]
    cfg_dir = Path(paths["sft_config"]).parent
    cfg_dir.mkdir(parents=True, exist_ok=True)

    sft_raw = yaml.safe_load((ROOT / spec.sft_recipe).read_text(encoding="utf-8"))
    sft_raw.update(
        model_name_or_path=spec.base_model_id,
        model_revision=spec.base_revision,
        dataset=paths["sft_dataset"],
        output_dir=paths["sft_output_dir"],
        seed=spec.seed,
        report_to="none",
        push_to_hub=False,
    )
    sft_cfg_path = Path(paths["sft_config"])
    sft_cfg_path.write_text(yaml.safe_dump(sft_raw, sort_keys=False), encoding="utf-8")

    grpo_raw = yaml.safe_load((ROOT / spec.grpo_recipe).read_text(encoding="utf-8"))
    grpo_raw["model_name_or_path"] = paths["sft_merged_dir"]
    grpo_raw["dataset"] = paths["grpo_dataset"]
    grpo_raw["output_dir"] = paths["grpo_output_dir"]
    grpo_raw["rollout_server_url"] = plan["rollout_url"]
    grpo_raw["seed"] = spec.seed
    grpo_raw["report_to"] = "none"
    env_kwargs = dict(grpo_raw.get("environment_kwargs") or {})
    env_kwargs["index_dir"] = paths["train_index_dir"]
    env_kwargs["white_circle"] = bool(plan["white_circle_enabled"])
    grpo_raw["environment_kwargs"] = env_kwargs
    grpo_cfg_path = Path(paths["grpo_config"])
    grpo_cfg_path.write_text(yaml.safe_dump(grpo_raw, sort_keys=False), encoding="utf-8")
    return sft_cfg_path, grpo_cfg_path


def _wait_for_vllm(rollout_url: str, timeout_s: int = 600) -> None:
    health = rollout_url.rstrip("/") + "/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(3)
    raise TimeoutError(f"vLLM rollout server at {health} did not become healthy within {timeout_s}s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=sorted(TRACKS), required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "halo-frugal-train",
        help="Directory outside the repository tree for downloaded data, configs, and checkpoints",
    )
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional pre-downloaded dataset directory")
    parser.add_argument("--rollout-url", default="http://127.0.0.1:8000")
    parser.add_argument("--external-vllm", action="store_true", help="Use an already-running vLLM server at --rollout-url")
    parser.add_argument("--vllm-gpu", default="0", help="CUDA_VISIBLE_DEVICES for vLLM rollout server")
    parser.add_argument("--trainer-gpu", default="1", help="CUDA_VISIBLE_DEVICES for GRPO trainer")
    parser.add_argument("--no-white-circle", action="store_true", help="Disable live White Circle API checks during GRPO")
    parser.add_argument("--dry-run", action="store_true", help="Print the full resolved 7-stage plan and exit offline")
    args = parser.parse_args(argv)

    spec = TRACKS[args.track]
    no_wc = args.no_white_circle or not os.environ.get("WHITE_CIRCLE_API_KEY", "").strip()
    plan = build_plan(
        spec,
        work_dir=args.work_dir,
        dataset_repo=args.dataset_repo,
        rollout_url=args.rollout_url,
        no_white_circle=no_wc,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    data_dir = args.data_dir or Path(plan["paths"]["data_dir"])
    if args.data_dir is None:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snapshot_download(
            repo_id=args.dataset_repo,
            repo_type="dataset",
            allow_patterns=["train/*", "checksums.json"],
            local_dir=str(data_dir),
        )
    else:
        plan["paths"]["sft_dataset"] = str(data_dir / spec.sft_dataset_rel)
        plan["paths"]["grpo_dataset"] = str(data_dir / spec.grpo_dataset_rel)
        plan["paths"]["train_index_dir"] = str(data_dir / "train/index/train")

    for rel, expected_sha in plan["expected_checksums"].items():
        actual_sha = sha256_file(data_dir / rel)
        if actual_sha != expected_sha:
            raise ValueError(f"checksum mismatch for {rel}: expected {expected_sha}, got {actual_sha}")

    render_resolved_configs(spec, plan)

    # Stage 2: Evidence SFT
    subprocess.run(plan["stages"]["2_evidence_sft"], cwd=ROOT, check=True)
    # Stage 4: Merge selected SFT checkpoint onto pinned base
    subprocess.run(plan["stages"]["4_merge_sft_adapter"], cwd=ROOT, check=True)

    # Stage 5 + 6: vLLM rollout server + Environmental GRPO
    vllm_proc: subprocess.Popen[bytes] | None = None
    try:
        if not args.external_vllm:
            vllm_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.vllm_gpu)
            vllm_proc = subprocess.Popen(plan["stages"]["5_vllm_rollout_server"], cwd=ROOT, env=vllm_env)
            _wait_for_vllm(args.rollout_url)
        trainer_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.trainer_gpu)
        subprocess.run(plan["stages"]["6_environmental_grpo"], cwd=ROOT, env=trainer_env, check=True)
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()

    # Stage 7: Merge selected GRPO checkpoint onto Stage-1 merged base
    staged_adapter = args.work_dir / "staged-grpo-adapter"
    if staged_adapter.exists():
        shutil.rmtree(staged_adapter)
    shutil.copytree(plan["paths"]["grpo_selected_checkpoint"], staged_adapter)
    cfg_path = staged_adapter / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = plan["paths"]["sft_merged_dir"]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    merge_final_cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(staged_adapter),
        "--output_dir",
        plan["paths"]["final_merged_dir"],
        "--dtype",
        "bfloat16",
        "--device_map",
        "auto",
    ]
    subprocess.run(merge_final_cmd, cwd=ROOT, check=True)
    print(f"Final merged checkpoint written to {plan['paths']['final_merged_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
