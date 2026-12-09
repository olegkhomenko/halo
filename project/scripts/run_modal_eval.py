"""Score a frozen split on one Modal H100 with the cached Qwen base."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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


def score(checkpoints: dict[str, str], seeds: list[int], split: str, base_override: str = "") -> bytes:
    """Run the local scorer and return compact reports through Modal's RPC."""
    results = []
    with TemporaryDirectory() as scratch:
        for seed in seeds:
            for label, checkpoint in checkpoints.items():
                if base_override and label != "base":
                    sys.path.insert(0, "/workspace/project/scripts")
                    import eval_model  # noqa: PLC0415
                    from halo_frugal.checkpoint_completer import MAX_NEW_TOKENS, CheckpointCompleter  # noqa: PLC0415
                    from halo_frugal.eval_agent import MAX_ROUNDS, PASSAGE_CHARS  # noqa: PLC0415

                    rows_path, index_dir, metadata = eval_model.release_inputs(REMOTE_RELEASE, split)
                    completer = CheckpointCompleter(checkpoint, base_checkpoint=base_override, local_only=True)
                    try:
                        report = eval_model.score_split(
                            rows_path=rows_path,
                            index_dir=index_dir,
                            checkpoint=checkpoint,
                            seed=seed,
                            completer=completer,
                        )
                        metadata["hardware"] = completer.hardware()
                    finally:
                        completer.close()
                    ckpt_path = Path(checkpoint)
                    is_adapter = (ckpt_path / "adapter_config.json").is_file()
                    if is_adapter:
                        weights = sorted(ckpt_path.glob("adapter_model*.safetensors"))
                        metadata["model_artifact"] = {
                            "checkpoint_path": str(ckpt_path),
                            "kind": "adapter",
                            "base_override": base_override,
                            "adapter_sha256": {
                                p.name: eval_model.file_digest(p) for p in [ckpt_path / "adapter_config.json", *weights]
                            },
                        }
                    else:
                        weights = sorted(ckpt_path.glob("model*.safetensors"))
                        metadata["model_artifact"] = {
                            "checkpoint_path": str(ckpt_path),
                            "kind": "merged",
                            "merged_sha256": {
                                p.name: eval_model.file_digest(p) for p in [ckpt_path / "config.json", *weights]
                            },
                        }
                    metadata["scorer_sha256"] = {
                        path.name: eval_model.file_digest(path)
                        for path in (
                            Path("/workspace/project/scripts/eval_model.py"),
                            *(Path("/workspace/project/src/halo_frugal") / f"{mod}.py"
                              for mod in ("checkpoint_completer", "eval_agent", "eval_score", "index_store")),
                        )
                    }
                    report.update(
                        metadata,
                        split=split,
                        decoding={
                            "do_sample": False,
                            "max_new_tokens_per_turn": MAX_NEW_TOKENS,
                            "max_rounds": MAX_ROUNDS,
                            "passage_characters": PASSAGE_CHARS,
                            "token_unit": "generated_tokens",
                        },
                    )
                    results.append({"model": label, "seed": seed, "report": report})
                    continue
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
    payload = gzip.compress(json.dumps(results, separators=(",", ":")).encode("utf-8"), mtime=0)
    if len(payload) >= 1024 * 1024:
        raise RuntimeError("compressed evaluation exceeds the inline report budget")
    return payload


def main() -> int:
    """Mount only immutable evaluator inputs and existing weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sft", action="store_true")
    parser.add_argument("--evidence-sft-run", help="score a saved evidence SFT run on validation")
    parser.add_argument("--evidence-sft-step", type=int, action="append",
                        help="checkpoint step(s) for --evidence-sft-run (default: 100)")
    parser.add_argument("--local-adapter", type=Path)
    parser.add_argument("--named-adapter", action="append",
                        help="validation-only label=path pairs for local PEFT adapters")
    parser.add_argument("--merged-base-rel", default="",
                        help="validation-only path under /mnt/halo for a merged base checkpoint")
    parser.add_argument("--merged-candidate-rel", default="",
                        help="path under /mnt/halo for a standalone merged nominated checkpoint")
    parser.add_argument("--skip-base", action="store_true",
                        help="validation-only: omit base model when comparing adapters")
    parser.add_argument("--parallel-validation", action="store_true")
    parser.add_argument("--parallel-pairs", action="store_true",
                        help="Run each public seed's base and adapter sequentially on its own H100.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new report path")
    if args.evidence_sft_run and (args.split != "val" or not args.evidence_sft_run.isascii()
                                  or not args.evidence_sft_run.replace("-", "").isalnum()):
        parser.error("use an alphanumeric evidence run ID on the validation split")
    if args.evidence_sft_step and not args.evidence_sft_run:
        parser.error("use --evidence-sft-step together with --evidence-sft-run")
    if (args.named_adapter or args.merged_base_rel or args.skip_base) and args.split != "val":
        parser.error("--named-adapter, --merged-base-rel, and --skip-base are for validation only")
    if args.split == "test" and int(args.sft) + int(args.local_adapter is not None) + int(bool(args.merged_candidate_rel)) != 1:
        parser.error("test requires exactly one nominated adapter or merged candidate")
    if args.parallel_validation and args.split != "val":
        parser.error("run the public comparison as paired runs on one H100")
    if args.parallel_pairs and (args.split != "test" or len(args.seed) != 3 or len(set(args.seed)) != 3):
        parser.error("parallel public pairs require three distinct test seeds")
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
    checkpoints = {} if args.skip_base else {"base": str(BASE)}
    if args.sft:
        checkpoints["sft"] = str(SFT_ADAPTER)
    if args.evidence_sft_run:
        steps = args.evidence_sft_step or [100]
        for step in steps:
            label = "evidence_sft" if len(steps) == 1 and step == 100 else f"evidence_sft_step{step}"
            checkpoints[label] = str(CACHE / "halo-frugal/evidence-sft" / args.evidence_sft_run / f"checkpoint-{step}")
    if args.local_adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            image = image.add_local_file(args.local_adapter / name, f"/local-adapter/{name}")
        checkpoints["grpo"] = "/local-adapter"
    for spec in args.named_adapter or []:
        label, _, raw_path = spec.partition("=")
        if not label or not raw_path:
            parser.error(f"invalid --named-adapter {spec!r}; use label=/path/to/adapter")
        adapter_dir = Path(raw_path)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            image = image.add_local_file(adapter_dir / name, f"/named-adapters/{label}/{name}")
        checkpoints[label] = f"/named-adapters/{label}"
    if args.merged_candidate_rel:
        checkpoints["grpo_v5_merged"] = str(CACHE / args.merged_candidate_rel)
    base_override = str(CACHE / args.merged_base_rel) if args.merged_base_rel else (
        str(CACHE / args.merged_candidate_rel) if args.merged_candidate_rel else ""
    )

    app = modal.App("halo-frugal-compare")
    volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
    run = app.function(
        image=image, gpu="H100", volumes={str(CACHE): volume}, timeout=3600,
        block_network=True, serialized=True, include_source=False,
    )(score)
    if args.parallel_pairs:
        evaluations = [(checkpoints, [seed]) for seed in args.seed]
    elif args.parallel_validation:
        evaluations = [({label: path}, args.seed) for label, path in checkpoints.items()]
    else:
        evaluations = [(checkpoints, args.seed)]
    with app.run(), ThreadPoolExecutor(max_workers=len(evaluations)) as pool:
        # Synchronous calls can return reports inline from a network-isolated worker.
        jobs = [pool.submit(run.remote, models, seeds, args.split, base_override) for models, seeds in evaluations]
        result = [report for job in jobs for report in json.loads(gzip.decompress(job.result()))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
