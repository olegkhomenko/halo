"""Evaluate Base, SFT v4, and merged GRPO v5 in parallel on the 100% open-licensed fresh holdout."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")
BASE_LOCAL = CACHE / "hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots" / BASE_MODEL["revision"]


def eval_one_remote(label: str, checkpoint_path: str, base_override: str, seed: int) -> bytes:
    import sys as _sys  # noqa: PLC0415

    _sys.path.insert(0, "/workspace/project/src")
    _sys.path.insert(0, "/workspace/project/scripts")
    import eval_model  # noqa: PLC0415
    from halo_frugal.checkpoint_completer import CheckpointCompleter  # noqa: PLC0415

    completer = CheckpointCompleter(
        checkpoint_path,
        base_checkpoint=base_override or checkpoint_path,
        local_only=True,
    )
    try:
        report = eval_model.score_split(
            rows_path=Path("/fresh/val.jsonl"),
            index_dir=Path("/fresh/index/val"),
            checkpoint=checkpoint_path,
            seed=seed,
            completer=completer,
        )
    finally:
        completer.close()
    return gzip.compress(json.dumps({"model": label, "seed": seed, "report": report}).encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-dir", type=Path, default=ROOT / "project/artifacts/fresh_holdout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate", action="append", default=[], help="optional label=rel_path under /mnt/halo")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100"))
        .entrypoint([])
        .env({"PYTHONPATH": "/workspace/project/src", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(ROOT / "project/src/halo_frugal", "/workspace/project/src/halo_frugal", ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_file(ROOT / "project/scripts/eval_model.py", "/workspace/project/scripts/eval_model.py")
        .add_local_file(args.fresh_dir / "val.jsonl", "/fresh/val.jsonl")
        .add_local_dir(args.fresh_dir / "index/val", "/fresh/index/val")
    )
    app = modal.App("halo-frugal-fresh-eval")
    volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
    fn = app.function(
        image=image,
        gpu="H100",
        volumes={str(CACHE): volume},
        timeout=3600,
        block_network=True,
        serialized=True,
        include_source=False,
    )(eval_one_remote)

    if args.candidate:
        specs = []
        for item in args.candidate:
            label, rel = item.split("=", 1)
            specs.append((label.strip(), str(CACHE / rel.strip()), ""))
    else:
        specs = [
            ("base", str(BASE_LOCAL), ""),
            ("sft_v4_step200", str(CACHE / "halo-frugal/evidence-sft/train-tier2-v4/checkpoint-200"), str(BASE_LOCAL)),
            ("grpo_v5_step75_merged", str(CACHE / "halo-frugal/merged/grpo-v5-step75-merged"), ""),
        ]
    with app.run(), ThreadPoolExecutor(max_workers=len(specs)) as pool:
        jobs = [pool.submit(fn.remote, label, path, base_ov, args.seed) for label, path, base_ov in specs]
        results = [json.loads(gzip.decompress(j.result())) for j in jobs]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(results)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
