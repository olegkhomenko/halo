"""Launch the smoke test or the SFT run on Modal.

Environmental GRPO needs a vLLM server that can join the trainer over NCCL.
Halo's Modal page has no recipe for that server. This script runs SFT on Modal.
`full` runs that SFT, then prints the Hugging Face Jobs commands for vLLM and
the trainer. Pass --rollout-url only for an address the Modal function can
reach over NCCL.

    python project/scripts/run_modal_train.py --print smoke
    modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b --gpu H100
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    """The checkout locally, and /workspace when Modal runs this file from /root."""
    file = Path(__file__).resolve()
    if len(file.parents) > 2:
        candidate = file.parents[2]
        if (candidate / "project").is_dir():
            return candidate
    return Path("/workspace")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.launch import (  # noqa: E402
    hf_jobs,
    modal_remote,
    recipe_for,
    trainer_image,
)

VOLUME_MOUNT = "/mnt/halo"


def _gpu_from_argv(default: str = "H100") -> str:
    if "--gpu" in sys.argv:
        index = sys.argv.index("--gpu")
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return os.environ.get("HALO_FRUGAL_GPU", default)


def _print_requested() -> bool:
    return "--print" in sys.argv


def print_plan(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Print the Modal remote command.")
    parser.add_argument("mode", nargs="?", default="smoke", choices=("smoke", "sft", "grpo", "full"))
    parser.add_argument("--mode", dest="mode_flag", choices=("smoke", "sft", "grpo", "full"))
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--gpu", default="H200")
    parser.add_argument("--no-white-circle", action="store_true")
    parser.add_argument("--rollout-url", default="")
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args(argv)
    mode = args.mode_flag or args.mode
    model = recipe_for(args.model)
    stages = ["smoke"] if mode == "smoke" else ["sft"] if mode == "sft" else ["grpo"] if mode == "grpo" else ["sft"]
    for stage in stages:
        command = modal_remote(
            model,
            stage=stage,
            output_dir=f"{VOLUME_MOUNT}/halo-frugal/{stage}-{model.key}",
            rollout_url=args.rollout_url,
            no_white_circle=args.no_white_circle,
        )
        print(" ".join(command))
    if mode == "full" and not args.rollout_url:
        print("GRPO stays on Hugging Face Jobs. Weight sync needs NCCL between the trainer and vLLM.")
        gpu = "H200" if args.gpu != "RTX 6000 PRO" else "RTX 6000 PRO"
        for command in hf_jobs(
            model,
            stage="grpo",
            gpu=gpu,
            bucket=os.environ.get("HF_BUCKET", ""),
            no_white_circle=args.no_white_circle,
        ):
            print(" ".join(command))
    elif mode == "full" and args.rollout_url:
        command = modal_remote(
            model,
            stage="grpo",
            output_dir=f"{VOLUME_MOUNT}/halo-frugal/grpo-{model.key}",
            rollout_url=args.rollout_url,
            no_white_circle=args.no_white_circle,
        )
        print(" ".join(command))
    return 0


if _print_requested():
    raise SystemExit(print_plan())

if __name__ == "__main__":
    print(
        "Launch with: modal run project/scripts/run_modal_train.py --mode sft --gpu H100",
        file=sys.stderr,
    )
    print("Print the command with: python project/scripts/run_modal_train.py --print smoke", file=sys.stderr)
    raise SystemExit(2)

import modal  # noqa: E402

GPU = _gpu_from_argv()
app = modal.App("halo-frugal")
image = (
    modal.Image.from_registry(trainer_image(GPU))
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace/project/src",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf/datasets",
            "TMPDIR": f"{VOLUME_MOUNT}/tmp",
            "HALO_DATA_ROOT": VOLUME_MOUNT,
        }
    )
    .add_local_dir(str(ROOT / "project"), remote_path="/workspace/project")
)
volume = modal.Volume.from_name("halo-frugal", create_if_missing=True, version=2)


def _run(command: list[str]) -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "halo-frugal"):
        Path(VOLUME_MOUNT, subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    subprocess.run(command, check=True, cwd="/workspace")
    volume.commit()


def _adapter_dir(output_dir: str) -> Path:
    root = Path(output_dir)
    if (root / "adapter_config.json").is_file():
        return root
    found = [
        path
        for path in root.glob("checkpoint-*")
        if path.is_dir() and (path / "adapter_config.json").is_file()
    ]
    if not found:
        raise FileNotFoundError(f"no adapter_config.json under {output_dir}")

    def _step(path: Path) -> int:
        return int(path.name.split("-")[-1])

    return max(found, key=_step)


SLICE_ROWS = Path("/workspace/project/artifacts/eval/slice/sglang.jsonl")
SLICE_INDEX = Path("/workspace/project/artifacts/index/sglang")


def _score(checkpoint: str) -> dict:
    from halo_frugal.checkpoint_completer import CheckpointCompleter  # noqa: PLC0415

    sys.path.insert(0, "/workspace/project/scripts")
    import eval_model  # noqa: PLC0415

    if not SLICE_ROWS.is_file():
        raise FileNotFoundError(f"missing SGLang rows at {SLICE_ROWS}")
    if not (SLICE_INDEX / "documents.json").is_file():
        raise FileNotFoundError(f"missing SGLang index at {SLICE_INDEX}")
    completer = CheckpointCompleter(checkpoint)
    try:
        return eval_model.score_split(
            rows_path=SLICE_ROWS,
            index_dir=SLICE_INDEX,
            checkpoint=checkpoint,
            seed=0,
            completer=completer,
        )
    finally:
        completer.close()


def _write_dev_check(payload: dict) -> None:
    destination = ROOT / "project" / "artifacts" / "eval" / "slice"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("base", "trained"):
        report = payload[name]
        safe = str(report["checkpoint"]).replace("/", "__")
        path = destination / f"{name}-{safe}-seed0.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    labels = (
        "exact_parameter",
        "multi_hop",
        "abstention_accuracy",
        "citation_precision",
        "tool_calls",
        "total_tokens",
        "malformed_calls",
    )
    print(f"{'metric':<24} {'base':>12} {'trained':>12}")
    for label in labels:
        base = payload["base"].get(label)
        trained = payload["trained"].get(label)
        print(f"{label:<24} {base!s:>12} {trained!s:>12}")


@app.function(
    image=image,
    gpu=GPU,
    volumes={VOLUME_MOUNT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train(stage: str, output_dir: str, rollout_url: str, no_white_circle: bool, model_key: str) -> dict | None:
    model = recipe_for(model_key)
    command = modal_remote(
        model,
        stage=stage,
        output_dir=output_dir,
        rollout_url=rollout_url,
        no_white_circle=no_white_circle,
    )
    _run(command)
    if stage != "sft":
        return None
    adapter = _adapter_dir(output_dir)
    print(f"scoring base {model.weights}", flush=True)
    base = _score(model.weights)
    print(f"scoring adapter {adapter}", flush=True)
    trained = _score(str(adapter))
    volume.commit()
    return {
        "kind": "slice",
        "train_sites": [
            "stripe",
            "duckdb",
            "fastapi",
            "uv",
            "cloudflare-workers",
            "adapty",
            "amplitude",
            "neon",
        ],
        "scored_sites": ["sglang"],
        "base": base,
        "trained": trained,
    }


@app.local_entrypoint()
def main(mode: str = "smoke", model: str = "qwen3-4b", no_white_circle: bool = False, rollout_url: str = "") -> None:
    chosen = recipe_for(model)
    if mode == "smoke":
        train.remote("smoke", f"{VOLUME_MOUNT}/halo-frugal/smoke-{chosen.key}", "", no_white_circle, chosen.key)
        return
    if mode in {"sft", "full"}:
        payload = train.remote(
            "sft",
            f"{VOLUME_MOUNT}/halo-frugal/sft-{chosen.key}-eight-sites",
            "",
            no_white_circle,
            chosen.key,
        )
        if payload:
            _write_dev_check(payload)
        if mode == "sft":
            return
    if mode == "grpo" or (mode == "full" and rollout_url):
        train.remote(
            "grpo",
            f"{VOLUME_MOUNT}/halo-frugal/grpo-{chosen.key}",
            rollout_url,
            no_white_circle,
            chosen.key,
        )
        return
    if mode == "full":
        print("SFT finished on Modal. GRPO needs a rollout server on the same NCCL fabric.")
        print("The Hugging Face command is: project/scripts/run_hf_job.sh grpo")
        raise SystemExit(2)
    raise SystemExit(f"unknown mode {mode}")
