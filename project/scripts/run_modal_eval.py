"""Score a frozen split on one Modal H100 with the cached Qwen base."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")
SFT_ADAPTER = CACHE / "halo-frugal/sft-qwen3-4b-eight-sites/checkpoint-100"
BASE = CACHE / "hf/hub" / f"models--{BASE_MODEL['id'].replace('/', '--')}" / "snapshots" / BASE_MODEL["revision"]
REMOTE_RELEASE = Path("/release/manifest.json")


def score(checkpoints: dict[str, str], seeds: list[int], split: str) -> list[dict]:
    """Run the production scorer with local files and return each paired report."""
    results = []
    with TemporaryDirectory() as scratch:
        for seed in seeds:
            for label, checkpoint in checkpoints.items():
                output = Path(scratch) / f"{label}-{seed}"
                command = [
                    sys.executable, "/workspace/project/scripts/eval_model.py", "--split", split,
                    "--release", str(REMOTE_RELEASE), "--checkpoint", checkpoint,
                    "--output-dir", str(output), "--seed", str(seed),
                ]
                if label != "base":
                    command.extend(["--base-checkpoint", str(BASE)])
                subprocess.run(command, check=True)
                reports = list(output.glob("*.json"))
                if len(reports) != 1:
                    raise RuntimeError(f"expected one evaluation report in {output}, got {len(reports)}")
                results.append({"model": label, "seed": seed, "report": json.loads(reports[0].read_text())})
    return results


def main() -> int:
    """Mount only immutable evaluator inputs and existing weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sft", action="store_true")
    parser.add_argument("--local-adapter", type=Path)
    parser.add_argument("--parallel-validation", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new report path")
    if args.split == "test" and int(args.sft) + int(args.local_adapter is not None) != 1:
        parser.error("test requires exactly one nominated adapter")
    if args.parallel_validation and args.split != "val":
        parser.error("run the public comparison as paired runs on one H100")
    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100")).entrypoint([])
        .env({"PYTHONPATH": "/workspace/project/src", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(ROOT / "project" / "src" / "halo_frugal", "/workspace/project/src/halo_frugal",
                       ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_file(ROOT / "project" / "scripts" / "eval_model.py", "/workspace/project/scripts/eval_model.py")
        .add_local_file(ROOT / "project" / "sites.json", "/workspace/project/sites.json")
        .add_local_file(args.release, str(REMOTE_RELEASE))
        .add_local_file(args.release.parent / f"{args.split}.jsonl", f"/release/{args.split}.jsonl")
        .add_local_dir(args.release.parent / "index" / args.split, f"/release/index/{args.split}")
    )
    checkpoints = {"base": str(BASE)}
    if args.sft:
        checkpoints["sft"] = str(SFT_ADAPTER)
    if args.local_adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            image = image.add_local_file(args.local_adapter / name, f"/local-adapter/{name}")
        checkpoints["grpo"] = "/local-adapter"

    app = modal.App("halo-frugal-compare")
    volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
    run = app.function(
        image=image, gpu="H100", volumes={str(CACHE): volume}, timeout=3600,
        block_network=True, serialized=True, include_source=False,
    )(score)
    with app.run():
        if args.parallel_validation:
            jobs = [run.spawn({label: path}, args.seed, args.split) for label, path in checkpoints.items()]
            result = [report for job in jobs for report in job.get()]
        else:
            result = run.remote(checkpoints, args.seed, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
