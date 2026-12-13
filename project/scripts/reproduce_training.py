"""End-to-end clean-checkout v2 training reproduction for Halo-Frugal (`ft-mistral` and `ft-hf`).

Keeps v2 reproduction strictly separate from v3 experiments and retains the original v2
recipes, dataset checksums, and scoring behavior.

Enforces three Halo 1.3.0 production contracts:
  1. Canonical White Circle environment variables (`WHITECIRCLE_API_KEY` and
     `WHITECIRCLE_ENVIRONMENT_ID`, plus optional disable switch `HALO_FRUGAL_WHITE_CIRCLE=0`).
  2. Fails early before downloading or launching if live White Circle is enabled and either
     canonical credential is missing (never silently disables live White Circle).
  3. Runs the vLLM rollout server and the Halo trainer in separate Halo 1.3.0 containers
     (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` and
     `public.ecr.aws/whitecircle/halo:hopper-1.3.0` / `blackwell-1.3.0`).

Usage:
  # Live White Circle mode (requires WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID):
  python project/scripts/reproduce_training.py --track ft-mistral --work-dir /tmp/halo-frugal-train-mistral --dry-run

  # Explicit offline / no-White-Circle mode:
  python project/scripts/reproduce_training.py --track ft-mistral --work-dir /tmp/halo-frugal-train-mistral --no-white-circle --dry-run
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
SRC = ROOT / "project" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from halo_frugal.launch import VLLM_IMAGE, trainer_image  # noqa: E402
from halo_frugal.rewards import (  # noqa: E402
    API_KEY_VARIABLE,
    ENVIRONMENT_ID_VARIABLE,
    SWITCH_VARIABLE,
    white_circle_enabled,
)

DEFAULT_DATASET_REPO = "okkkk3/halo-frugal-open-docs"
# The Hub revision includes the dataset card. Training files are verified separately below.
DEFAULT_DATASET_REVISION = "21630b28a8480b4e64c64f0cc2cd7273b8bb21b9"
REQUIRED_WHITE_CIRCLE_VARS = (API_KEY_VARIABLE, ENVIRONMENT_ID_VARIABLE)
EXTERNAL_DATA_MOUNT = "/v2-data"
_RESERVED_MOUNT_TARGETS = {"/", "/workspace", EXTERNAL_DATA_MOUNT, "/etc", "/usr", "/bin", "/var", "/proc", "/sys"}

TRAIN_INDEX_CHECKSUMS: dict[str, str] = {
    "train/index/train/documents.json": "fa33484e417b04dee873822123cb81fc4becf114955ef6d6c93d66eabb8913ee",
    "train/index/train/bm25.json": "0de3536ca1d6937ae7944502e8df025c1262ea427a0eb7db149ce59a993bbffd",
    "train/index/train/hybrid.json": "422a9ee1470db6e4498f219f13ce2ea87165ee2a93b398fef310284c2b0fcfc1",
}


class MissingCredentialsError(RuntimeError):
    """Raised early when live White Circle verification lacks canonical credentials."""


class UnsupportedDataPathError(ValueError):
    """Raised when an external --data-dir path cannot be safely mounted read-only."""


class RolloutIdentityError(RuntimeError):
    """Raised when a managed or external vLLM server fails readiness or serves the wrong model."""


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


def verify_white_circle_credentials(
    *,
    white_circle: bool,
    env: dict[str, str] | None = None,
) -> dict[str, bool]:
    """Fail early when live White Circle is enabled and canonical credentials are missing.

    Returns a sanitized presence map (`{var_name: bool}`) containing no secret values.
    """
    source = os.environ if env is None else env
    presence = {name: bool(str(source.get(name, "")).strip()) for name in REQUIRED_WHITE_CIRCLE_VARS}
    if white_circle:
        missing = [name for name, present in presence.items() if not present]
        if missing:
            raise MissingCredentialsError(
                "Live White Circle verification is enabled but required canonical environment "
                f"variable(s) are missing: {', '.join(missing)}. Set both "
                f"{API_KEY_VARIABLE} and {ENVIRONMENT_ID_VARIABLE}, or pass --no-white-circle "
                f"(or set {SWITCH_VARIABLE}=0) to run explicitly without live White Circle."
            )
    return presence


def validate_external_data_dir(data_dir: Path, *, require_exists: bool = False) -> Path:
    """Validate an external --data-dir path for safe read-only Docker mounting, or reject explicitly."""
    raw = str(data_dir)
    if not raw.strip() or any(ch in raw for ch in (":", "\n", "\r", "\x00")):
        raise UnsupportedDataPathError(f"unsupported external data-dir path (contains forbidden characters): {raw!r}")
    if data_dir.is_symlink():
        raise UnsupportedDataPathError(f"unsupported external data-dir path (symlinks are disallowed): {raw!r}")
    resolved = data_dir.expanduser().resolve()
    if str(resolved) in _RESERVED_MOUNT_TARGETS:
        raise UnsupportedDataPathError(f"unsupported external data-dir path (reserved mount target): {resolved}")
    if require_exists and not resolved.is_dir():
        raise UnsupportedDataPathError(f"external data-dir does not exist or is not a directory: {resolved}")
    return resolved


def validate_dataset_revision(dataset_revision: str | None, *, using_external_data_dir: bool) -> str | None:
    """Require a 40-char pinned commit SHA when downloading from Hugging Face Hub."""
    if using_external_data_dir:
        return dataset_revision
    if not dataset_revision:
        raise ValueError(
            "Pin --dataset-revision to a 40-character Hugging Face dataset commit SHA when downloading from Hub "
            "(or pass --data-dir pointing to a verified local dataset copy)."
        )
    rev = dataset_revision.strip()
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev.lower()):
        raise ValueError(
            f"--dataset-revision must be a 40-character hex commit SHA (got {dataset_revision!r}); "
            "floating refs like 'main' are refused."
        )
    return rev.lower()


def verify_dataset_and_index_checksums(data_dir: Path, expected_checksums: dict[str, str]) -> dict[str, str]:
    """Verify SHA-256 digests for SFT, GRPO, and all three training index files on disk."""
    verified: dict[str, str] = {}
    for rel, expected_sha in expected_checksums.items():
        target = data_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"required v2 dataset/index file missing: {target}")
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(f"checksum mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
        verified[rel] = actual_sha
    return verified


def _docker_trainer_cmd(
    image: str,
    *,
    gpu_device: str,
    work_dir: Path,
    inner_cmd: list[str],
    pass_white_circle_env: bool = False,
    external_data_dir: Path | None = None,
) -> list[str]:
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        f"device={gpu_device}",
        "--network",
        "host",
        "--ipc",
        "host",
        "-v",
        f"{ROOT}:/workspace",
        "-v",
        f"{work_dir}:{work_dir}",
    ]
    if external_data_dir is not None:
        cmd.extend(["-v", f"{external_data_dir}:{EXTERNAL_DATA_MOUNT}:ro"])
    cmd.extend(
        [
            "-w",
            "/workspace",
            "-e",
            "PYTHONPATH=/workspace:/workspace/project/src",
        ]
    )
    if pass_white_circle_env:
        # Pass variable names only so docker inherits from the host env without printing secrets.
        for name in REQUIRED_WHITE_CIRCLE_VARS:
            cmd.extend(["-e", name])
    cmd.append(image)
    cmd.extend(inner_cmd)
    return cmd


def _docker_vllm_cmd(
    *,
    container_name: str,
    gpu_device: str,
    work_dir: Path,
    served_model: str,
    tool_parser: str,
    extra_args: tuple[str, ...],
) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--gpus",
        f"device={gpu_device}",
        "--network",
        "host",
        "--ipc",
        "host",
        "-v",
        f"{work_dir}:{work_dir}:ro",
        VLLM_IMAGE,  # Dockerfile.vllm already supplies the vllm serve entrypoint.
        served_model,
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
        tool_parser,
        "--moe-backend",
        "triton",
        *extra_args,
    ]


def build_plan(
    spec: TrackSpec,
    *,
    work_dir: Path,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    dataset_revision: str | None = DEFAULT_DATASET_REVISION,
    data_dir: Path | None = None,
    rollout_url: str = "http://127.0.0.1:8000",
    expected_served_model: str | None = None,
    external_vllm: bool = False,
    no_white_circle: bool = False,
    gpu: str = "H200",
    vllm_gpu: str = "0",
    trainer_gpu: str = "1",
    env: dict[str, str] | None = None,
    require_data_dir_exists: bool = False,
) -> dict[str, Any]:
    """Build the v2 7-stage execution plan with separate 1.3.0 trainer and vLLM containers."""
    work_dir = work_dir.expanduser().resolve()
    source_env = os.environ if env is None else env
    enabled = (
        white_circle_enabled(True)
        if env is None
        else env.get(SWITCH_VARIABLE, "").strip().lower() not in {"0", "false", "no", "off"}
    )
    wc_on = enabled and not no_white_circle
    cred_status = verify_white_circle_credentials(white_circle=wc_on, env=source_env)

    resolved_ext_data: Path | None = None
    if data_dir is not None:
        resolved_ext_data = validate_external_data_dir(data_dir, require_exists=require_data_dir_exists)
    pinned_rev = validate_dataset_revision(dataset_revision, using_external_data_dir=resolved_ext_data is not None)

    t_image = trainer_image(gpu)
    host_data_dir = resolved_ext_data if resolved_ext_data is not None else (work_dir / "data")
    container_data_root = Path(EXTERNAL_DATA_MOUNT) if resolved_ext_data is not None else host_data_dir
    sft_out = work_dir / "sft"
    sft_cfg = work_dir / "configs" / "sft.resolved.yaml"
    sft_ckpt = sft_out / spec.sft_selected_checkpoint
    sft_merged = work_dir / "sft-merged"
    grpo_out = work_dir / "grpo"
    grpo_cfg = work_dir / "configs" / "grpo.resolved.yaml"
    grpo_ckpt = grpo_out / spec.grpo_selected_checkpoint
    staged_grpo_adapter = work_dir / "staged-grpo-adapter"
    final_merged = work_dir / "final-merged"

    served_model_id = expected_served_model or str(sft_merged)
    vllm_container_name = f"halo-v2-vllm-{spec.track}"
    vllm_cmd = _docker_vllm_cmd(
        container_name=vllm_container_name,
        gpu_device=vllm_gpu,
        work_dir=work_dir,
        served_model=str(sft_merged),
        tool_parser=spec.vllm_tool_parser,
        extra_args=spec.vllm_extra_args,
    )
    grpo_inner = ["python", "project/scripts/train_grpo.py", str(grpo_cfg)]
    if not wc_on:
        grpo_inner.append("--no-white-circle")

    expected_checksums = {
        spec.sft_dataset_rel: spec.sft_dataset_sha256,
        spec.grpo_dataset_rel: spec.grpo_dataset_sha256,
        **TRAIN_INDEX_CHECKSUMS,
    }
    download_stage = (
        f"verify_local_readonly_data_dir({resolved_ext_data} -> {EXTERNAL_DATA_MOUNT}:ro)"
        if resolved_ext_data is not None
        else f"snapshot_download({dataset_repo}@{pinned_rev}, allow_patterns=['train/*', 'checksums.json']) -> {host_data_dir}"
    )

    return {
        "pipeline_version": "v2",
        "track": spec.track,
        "scoring_path": "legacy_v2_docs_index",
        "base_model_id": spec.base_model_id,
        "base_revision": spec.base_revision,
        "seed": spec.seed,
        "dataset_repo": dataset_repo,
        "dataset_revision": pinned_rev,
        "external_data_mount": f"{resolved_ext_data}:{EXTERNAL_DATA_MOUNT}:ro"
        if resolved_ext_data is not None
        else None,
        "work_dir": str(work_dir),
        "containers": {
            "trainer_image": t_image,
            "vllm_image": VLLM_IMAGE,
            "separate_containers": t_image != VLLM_IMAGE,
            "vllm_container_name": vllm_container_name,
        },
        "white_circle": {
            "enabled": wc_on,
            "canonical_env_vars": list(REQUIRED_WHITE_CIRCLE_VARS),
            "disable_switch_var": SWITCH_VARIABLE,
            "credentials_present": cred_status,
        },
        "rollout_verification": {
            "rollout_url": rollout_url,
            "external_vllm": external_vllm,
            "health_url": rollout_url.rstrip("/") + "/health",
            "models_url": rollout_url.rstrip("/") + "/v1/models",
            "expected_served_model": served_model_id,
            "enforced_for_managed_and_external": True,
        },
        "expected_checksums": expected_checksums,
        "paths": {
            "host_data_dir": str(host_data_dir),
            "data_dir": str(container_data_root),
            "sft_dataset": str(container_data_root / spec.sft_dataset_rel),
            "grpo_dataset": str(container_data_root / spec.grpo_dataset_rel),
            "train_index_dir": str(container_data_root / "train/index/train"),
            "sft_config": str(sft_cfg),
            "sft_output_dir": str(sft_out),
            "sft_selected_checkpoint": str(sft_ckpt),
            "sft_merged_dir": str(sft_merged),
            "grpo_config": str(grpo_cfg),
            "grpo_output_dir": str(grpo_out),
            "grpo_selected_checkpoint": str(grpo_ckpt),
            "staged_grpo_adapter_dir": str(staged_grpo_adapter),
            "final_merged_dir": str(final_merged),
        },
        "stages": {
            "1_download_dataset": download_stage,
            "2_evidence_sft": _docker_trainer_cmd(
                t_image,
                gpu_device=trainer_gpu,
                work_dir=work_dir,
                inner_cmd=["python", "scripts/training/sft.py", str(sft_cfg)],
                external_data_dir=resolved_ext_data,
            ),
            "3_select_sft_checkpoint": spec.sft_selected_checkpoint,
            "4_merge_sft_adapter": _docker_trainer_cmd(
                t_image,
                gpu_device=trainer_gpu,
                work_dir=work_dir,
                inner_cmd=[
                    "python",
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
            ),
            "5_vllm_rollout_server": vllm_cmd,
            "6_environmental_grpo": _docker_trainer_cmd(
                t_image,
                gpu_device=trainer_gpu,
                work_dir=work_dir,
                inner_cmd=grpo_inner,
                pass_white_circle_env=wc_on,
                external_data_dir=resolved_ext_data,
            ),
            "7_merge_grpo_adapter": _docker_trainer_cmd(
                t_image,
                gpu_device=trainer_gpu,
                work_dir=work_dir,
                inner_cmd=[
                    "python",
                    "scripts/after_training/merge_peft_adapters.py",
                    "--adapter_dir",
                    str(staged_grpo_adapter),
                    "--output_dir",
                    str(final_merged),
                    "--dtype",
                    "bfloat16",
                    "--device_map",
                    "auto",
                ],
            ),
        },
        "rollout_url": rollout_url,
        "white_circle_enabled": wc_on,
    }


def render_resolved_configs(spec: TrackSpec, plan: dict[str, Any]) -> tuple[Path, Path]:
    """Write self-contained v2 SFT and GRPO YAML configs with pinned revision, seed, and work_dir paths."""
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


def verify_rollout_server(
    rollout_url: str,
    *,
    expected_model_id: str,
    timeout_s: int = 600,
    poll_interval_s: float = 3.0,
    urlopen=urllib.request.urlopen,
) -> list[str]:
    """Verify BOTH `/health` readiness and `/v1/models` served model identity for managed or external vLLM."""
    base = rollout_url.rstrip("/")
    health_url = f"{base}/health"
    models_url = f"{base}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=5) as resp:
                if resp.status != 200:
                    raise RolloutIdentityError(f"{health_url} returned HTTP {resp.status}")
            with urlopen(models_url, timeout=5) as mresp:
                if mresp.status != 200:
                    raise RolloutIdentityError(f"{models_url} returned HTTP {mresp.status}")
                payload = json.loads(mresp.read().decode("utf-8"))
            served_ids = [str(item.get("id", "")) for item in (payload.get("data") or []) if item.get("id")]
            if expected_model_id not in served_ids:
                raise RolloutIdentityError(
                    f"vLLM server at {models_url} serves {served_ids!r}, expected {expected_model_id!r}"
                )
            return served_ids
        except RolloutIdentityError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(poll_interval_s)
    raise TimeoutError(
        f"vLLM rollout server at {rollout_url} did not pass readiness+identity within {timeout_s}s: {last_err}"
    )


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
    parser.add_argument(
        "--dataset-revision",
        default=DEFAULT_DATASET_REVISION,
        help="Pinned 40-char HF commit SHA for --dataset-repo (defaults to verified immutable SHA; floating refs refused)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Pre-downloaded local dataset directory (mounted read-only at /v2-data:ro inside trainer containers)",
    )
    parser.add_argument("--gpu", default="H200", choices=("H100", "H200", "B200", "RTX 6000 PRO"))
    parser.add_argument("--rollout-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--external-vllm", action="store_true", help="Use an already-running vLLM container at --rollout-url"
    )
    parser.add_argument(
        "--expected-served-model",
        default=None,
        help="Expected model ID reported by /v1/models on managed or external vLLM (defaults to sft_merged_dir)",
    )
    parser.add_argument("--vllm-gpu", default="0", help="Host GPU index for separate vLLM 1.3.0 container")
    parser.add_argument("--trainer-gpu", default="1", help="Host GPU index for separate Halo 1.3.0 trainer container")
    parser.add_argument(
        "--no-white-circle",
        action="store_true",
        help=f"Explicitly disable live White Circle API checks during GRPO (alternative: {SWITCH_VARIABLE}=0)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Verify plan and credentials, print sanitized JSON, and exit"
    )
    args = parser.parse_args(argv)

    spec = TRACKS[args.track]
    try:
        plan = build_plan(
            spec,
            work_dir=args.work_dir,
            dataset_repo=args.dataset_repo,
            dataset_revision=args.dataset_revision,
            data_dir=args.data_dir,
            rollout_url=args.rollout_url,
            expected_served_model=args.expected_served_model,
            external_vllm=args.external_vllm,
            no_white_circle=args.no_white_circle,
            gpu=args.gpu,
            vllm_gpu=args.vllm_gpu,
            trainer_gpu=args.trainer_gpu,
            require_data_dir_exists=not args.dry_run,
        )
    except (MissingCredentialsError, UnsupportedDataPathError, ValueError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2

    if args.dry_run:
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return 0

    host_data_dir = Path(plan["paths"]["host_data_dir"])
    if args.data_dir is None:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snapshot_download(
            repo_id=args.dataset_repo,
            repo_type="dataset",
            revision=plan["dataset_revision"],
            allow_patterns=["train/*", "checksums.json"],
            local_dir=str(host_data_dir),
        )

    verify_dataset_and_index_checksums(host_data_dir, plan["expected_checksums"])
    render_resolved_configs(spec, plan)

    # Stage 2 & 4: Evidence SFT + Stage-1 merge inside Halo 1.3.0 trainer container
    subprocess.run(plan["stages"]["2_evidence_sft"], cwd=ROOT, check=True)
    subprocess.run(plan["stages"]["4_merge_sft_adapter"], cwd=ROOT, check=True)

    # Stage 5 + 6: Separate vLLM 1.3.0 rollout container + Halo 1.3.0 trainer container
    vllm_proc: subprocess.Popen[bytes] | None = None
    vllm_name = plan["containers"]["vllm_container_name"]
    expected_served = plan["rollout_verification"]["expected_served_model"]
    try:
        if not args.external_vllm:
            vllm_proc = subprocess.Popen(plan["stages"]["5_vllm_rollout_server"], cwd=ROOT)
        # Verify BOTH readiness (/health) and served model identity (/v1/models) for managed AND external servers
        verify_rollout_server(args.rollout_url, expected_model_id=expected_served)
        subprocess.run(plan["stages"]["6_environmental_grpo"], cwd=ROOT, check=True)
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            subprocess.run(["docker", "stop", vllm_name], check=False)
            try:
                vllm_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()

    # Stage 7: Merge selected GRPO checkpoint onto Stage-1 merged base inside Halo 1.3.0 trainer container
    staged_adapter = Path(plan["paths"]["staged_grpo_adapter_dir"])
    if staged_adapter.exists():
        shutil.rmtree(staged_adapter)
    shutil.copytree(plan["paths"]["grpo_selected_checkpoint"], staged_adapter)
    cfg_path = staged_adapter / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = plan["paths"]["sft_merged_dir"]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    subprocess.run(plan["stages"]["7_merge_grpo_adapter"], cwd=ROOT, check=True)
    sys.stdout.write(f"Final merged checkpoint written to {plan['paths']['final_merged_dir']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
