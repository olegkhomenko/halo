"""Command lines for the Halo-Frugal smoke test and the SFT then GRPO run.

Importing this module does not import Halo or Modal. The strings match the
keys in project/configs and the server flags in Halo 1.3.0's rollout docs.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HALO_VERSION = "1.3.0"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
TRAINER_IMAGES = {
    "H100": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}",
    "H200": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}",
    "B200": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_VERSION}",
    "RTX 6000 PRO": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_VERSION}",
}
HF_FLAVORS = {
    "H200": "h200",
    "RTX 6000 PRO": "rtx-pro-6000",
}
NETWORK_GROUP = "halo-frugal"
PYTHONPATH = "/workspace/project/src"


@dataclass(frozen=True)
class ModelRecipe:
    """One gate candidate and the checkpoint the configs actually load."""

    key: str
    gate_id: str
    weights: str
    tool_parser: str
    smoke_config: str
    sft_config: str
    grpo_config: str
    launcher: str
    rollout_thinking_false: bool


RECIPES = {
    "qwen3-4b": ModelRecipe(
        key="qwen3-4b",
        gate_id="Qwen/Qwen3-4B",
        weights="Qwen/Qwen3-4B-Instruct-2507",
        tool_parser="hermes",
        smoke_config="project/configs/smoke-qwen3-4b.yaml",
        sft_config="project/configs/sft-qwen3-4b.yaml",
        grpo_config="project/configs/grpo-qwen3-4b.yaml",
        launcher="python",
        rollout_thinking_false=False,
    ),
    "qwen3.5-4b": ModelRecipe(
        key="qwen3.5-4b",
        gate_id="Qwen/Qwen3.5-4B",
        weights="Qwen/Qwen3.5-4B",
        tool_parser="qwen3_xml",
        smoke_config="project/configs/smoke-qwen3.5-4b.yaml",
        sft_config="project/configs/sft-qwen3.5-4b.yaml",
        grpo_config="project/configs/grpo-qwen3.5-4b.yaml",
        launcher="torchrun",
        rollout_thinking_false=True,
    ),
}


def recipe_for(name: str) -> ModelRecipe:
    key = name.strip()
    if key not in RECIPES:
        known = ", ".join(RECIPES)
        raise ValueError(f"unknown model {name!r}; use one of {known}")
    return RECIPES[key]


def trainer_image(gpu: str) -> str:
    try:
        return TRAINER_IMAGES[gpu]
    except KeyError:
        known = ", ".join(TRAINER_IMAGES)
        raise ValueError(f"unknown GPU {gpu!r}; use one of {known}") from None


def hf_flavor(gpu: str, count: int = 1) -> str:
    """Hugging Face Jobs flavors named in human-docs/huggingface-jobs.md."""
    if count < 1:
        raise ValueError(f"GPU count must be >= 1, got {count}")
    if gpu == "H200":
        return "h200" if count == 1 else f"h200x{count}"
    if gpu == "RTX 6000 PRO":
        if count != 1:
            raise ValueError("the rtx-pro-6000 flavor in the Jobs table is one GPU")
        return HF_FLAVORS[gpu]
    raise ValueError(
        f"Hugging Face Jobs flavors in the Halo 1.3.0 table are h200 and rtx-pro-6000, got {gpu!r}"
    )


def _bash(command: str) -> list[str]:
    return ["bash", "-lc", command]


def sft_remote(model: ModelRecipe, *, smoke: bool, output_dir: str) -> list[str]:
    """One training command inside the Halo image, cwd /workspace."""
    config = model.smoke_config if smoke else model.sft_config
    prepare = "" if smoke else "python project/scripts/prepare_sft_warmup.py && "
    if model.launcher == "torchrun" and not smoke:
        train = (
            "torchrun --nproc_per_node=1 scripts/training/sft.py "
            f"{config} --report_to=none --output_dir={output_dir}"
        )
    else:
        train = f"python scripts/training/sft.py {config} --report_to=none --output_dir={output_dir}"
    return _bash(f"cd /workspace && export PYTHONPATH={PYTHONPATH} && {prepare}{train}")


def grpo_remote(
    model: ModelRecipe,
    *,
    output_dir: str,
    rollout_url: str,
    no_white_circle: bool,
    config_path: str | None = None,
) -> list[str]:
    flag = " --no-white-circle" if no_white_circle else ""
    config = config_path or model.grpo_config
    train = (
        f"python project/scripts/train_grpo.py {config} "
        f"--report_to=none --output_dir={output_dir} "
        f"--rollout_server_url={rollout_url}{flag}"
    )
    return _bash(f"cd /workspace && export PYTHONPATH={PYTHONPATH} && {train}")


def vllm_argv(model: ModelRecipe, *, served_model: str | None = None) -> list[str]:
    """vllm serve flags from the Halo 1.3.0 rollout page. Dense models omit routed experts."""
    return [
        "vllm",
        "serve",
        served_model or model.weights,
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
        model.tool_parser,
        "--moe-backend",
        "triton",
    ]


def hf_jobs(
    model: ModelRecipe,
    *,
    stage: str,
    gpu: str,
    bucket: str,
    no_white_circle: bool = False,
    config_path: str | None = None,
    vllm_model: str | None = None,
    output_dir: str | None = None,
    network_group: str = NETWORK_GROUP,
) -> list[list[str]]:
    """`hf jobs run` argv lists. `full` waits for SFT, then starts vLLM and the trainer."""
    if stage not in {"smoke", "sft", "grpo", "full"}:
        raise ValueError(f"unknown stage {stage!r}")
    stages = ["smoke"] if stage == "smoke" else ["sft", "grpo"] if stage == "full" else [stage]
    jobs: list[list[str]] = []
    for name in stages:
        if name == "grpo":
            jobs.append(
                _hf_vllm_job(
                    model,
                    gpu=gpu,
                    bucket=bucket if (vllm_model or "").startswith("/outputs/") else "",
                    served_model=vllm_model,
                    network_group=network_group,
                )
            )
            jobs.append(
                _hf_trainer_job(
                    model,
                    gpu=gpu,
                    bucket=bucket,
                    stage="grpo",
                    no_white_circle=no_white_circle,
                    detach=True,
                    config_path=config_path,
                    output_dir=output_dir,
                    network_group=network_group,
                )
            )
        else:
            jobs.append(
                _hf_trainer_job(
                    model,
                    gpu=gpu,
                    bucket=bucket,
                    stage=name,
                    no_white_circle=no_white_circle,
                    detach=stage != "full",
                )
            )
    return jobs


def _hf_prefix(
    name: str,
    flavor: str,
    *,
    bucket: str,
    secrets: list[str],
    extra: list[str],
    detach: bool,
) -> list[str]:
    command = ["hf", "jobs", "run"]
    if detach:
        command.append("--detach")
    command.extend(
        [
            "--name",
            name,
            "--flavor",
            flavor,
            "--timeout",
            "4h",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            f"PYTHONPATH={PYTHONPATH}",
            "-e",
            "HALO_IN_CONTAINER=1",
            "-v",
            "./project:/workspace/project",
        ]
    )
    if bucket:
        command.extend(["-v", f"hf://buckets/{bucket}:/outputs"])
    for secret in secrets:
        command.extend(["--secrets", secret])
    command.extend(extra)
    return command


def _hf_trainer_job(
    model: ModelRecipe,
    *,
    gpu: str,
    bucket: str,
    stage: str,
    no_white_circle: bool,
    detach: bool,
    config_path: str | None = None,
    output_dir: str | None = None,
    network_group: str = NETWORK_GROUP,
) -> list[str]:
    image = trainer_image(gpu)
    flavor = hf_flavor(gpu, 1)
    secrets = ["HF_TOKEN"]
    if stage == "grpo" and not no_white_circle:
        secrets.extend(["WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID"])
    if stage == "smoke":
        remote = sft_remote(model, smoke=True, output_dir=output_dir or f"/outputs/smoke-{model.key}")
        group: list[str] = []
    elif stage == "sft":
        remote = sft_remote(model, smoke=False, output_dir=output_dir or f"/outputs/sft-{model.key}")
        group = []
    else:
        url = "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
        remote = grpo_remote(
            model,
            output_dir=output_dir or f"/outputs/grpo-{model.key}-3",
            rollout_url=url,
            no_white_circle=no_white_circle,
            config_path=config_path,
        )
        group = ["--network-group", network_group]
    command = _hf_prefix(
        f"halo-frugal-{stage}-{model.key}",
        flavor,
        bucket=bucket,
        secrets=secrets,
        extra=group,
        detach=detach,
    )
    command.extend([image, "--", *remote])
    return command


def _hf_vllm_job(
    model: ModelRecipe,
    *,
    gpu: str,
    bucket: str = "",
    served_model: str | None = None,
    network_group: str = NETWORK_GROUP,
) -> list[str]:
    flavor = hf_flavor(gpu, 1)
    command = [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        f"halo-frugal-vllm-{model.key}",
        "--flavor",
        flavor,
        "--timeout",
        "4h",
        "--network-group",
        network_group,
        "--network-alias",
        "vllm",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "--secrets",
        "HF_TOKEN",
    ]
    if bucket:
        command.extend(["-v", f"hf://buckets/{bucket}:/outputs"])
    command.extend([VLLM_IMAGE, "--", *vllm_argv(model, served_model=served_model)])
    return command


def modal_remote(model: ModelRecipe, *, stage: str, output_dir: str, rollout_url: str, no_white_circle: bool) -> list[str]:
    """The command a Modal function runs. GRPO needs an NCCL-reachable rollout URL."""
    if stage == "smoke":
        return sft_remote(model, smoke=True, output_dir=output_dir)
    if stage == "sft":
        return sft_remote(model, smoke=False, output_dir=output_dir)
    if stage == "grpo":
        if not rollout_url:
            raise ValueError(
                "Modal has no rollout-server recipe. Pass a rollout URL on the same fabric, "
                "or run project/scripts/run_hf_job.sh full so the trainer and vLLM share a network group."
            )
        return grpo_remote(
            model,
            output_dir=output_dir,
            rollout_url=rollout_url,
            no_white_circle=no_white_circle,
        )
    raise ValueError(f"unknown stage {stage!r}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _require_inputs(stage: str) -> None:
    root = _repo_root()
    if stage == "smoke":
        needed = [root / "project" / "artifacts" / "model_gate" / "smoke.jsonl"]
    else:
        needed = [
            root / "project" / "artifacts" / "dataset" / "train.jsonl",
            root / "project" / "artifacts" / "index" / "train" / "documents.json",
        ]
    missing = [str(path) for path in needed if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing training input: " + ", ".join(missing))


def main_hf(argv: list[str] | None = None) -> int:
    """Print or submit the Hugging Face Jobs for one stage."""
    parser = argparse.ArgumentParser(description="Submit Halo-Frugal Hugging Face Jobs.")
    parser.add_argument("stage", choices=("smoke", "sft", "grpo", "full"))
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--gpu", default="H200")
    parser.add_argument("--bucket", default=os.environ.get("HF_BUCKET", ""))
    parser.add_argument("--config", default=None, help="optional GRPO YAML config path")
    parser.add_argument("--vllm-model", default=None, help="optional model path/ID for vLLM")
    parser.add_argument("--output-dir", default=None, help="optional /outputs/... directory")
    parser.add_argument("--network-group", default=NETWORK_GROUP)
    parser.add_argument("--no-white-circle", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    model = recipe_for(args.model)
    if not args.dry_run:
        if not args.bucket:
            print("set HF_BUCKET or pass --bucket", file=sys.stderr)
            return 1
        try:
            _require_inputs(args.stage)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    jobs = hf_jobs(
        model,
        stage=args.stage,
        gpu=args.gpu,
        bucket=args.bucket,
        no_white_circle=args.no_white_circle,
        config_path=args.config,
        vllm_model=args.vllm_model,
        output_dir=args.output_dir,
        network_group=args.network_group,
    )
    for command in jobs:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    return 0
