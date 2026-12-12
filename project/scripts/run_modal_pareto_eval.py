"""Measure the test-time tool-budget Pareto frontier (max_rounds sweep) on Modal H100s.

Loads each checkpoint once on its own H100 and evaluates across all requested round budgets
(default: 2, 3, 4, 6) on the 113-question open-licensed holdout without mutating eval_agent.py.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")
MINISTRAL_BASE_REL = "hf/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/fb3313d27dd71163eb24636a1845883489b542f2"


def summarize_pareto_report(
    label: str,
    budget: int,
    seed: int,
    hardware: str,
    report: dict,
) -> dict:
    """Summarize one score_split report with accurate per-task supported and turn-limit counts."""
    sel3 = (
        report["exact_parameter"]
        + report["multi_hop"]
        + report["abstention_accuracy"]
    ) / 3.0
    all5 = (
        report["exact_parameter"]
        + report["multi_hop"]
        + report["abstention_accuracy"]
        + report["citation_precision"]
        + report["troubleshooting"]
    ) / 5.0
    per_task = report.get("per_task") or []
    supported = sum(
        1 for row in per_task if row.get("question_type") != "abstention" and row.get("supported_urls")
    )
    turn_limit_hits = sum(
        1 for row in per_task if row.get("budget_outcome") not in ("completed", "answered")
    )
    total_tokens = int(report["total_tokens"])
    return {
        "model": label,
        "max_rounds": int(budget),
        "seed": int(seed),
        "hardware": hardware,
        "sel3_mean": round(sel3, 6),
        "all5_mean": round(all5, 6),
        "exact_parameter": report["exact_parameter"],
        "multi_hop": report["multi_hop"],
        "abstention_accuracy": report["abstention_accuracy"],
        "citation_precision": report["citation_precision"],
        "troubleshooting": report["troubleshooting"],
        "total_tokens": total_tokens,
        "tool_calls": report["tool_calls"],
        "malformed_calls": report["malformed_calls"],
        "turn_limit_hits": int(turn_limit_hits),
        "supported_answers": int(supported),
        "tokens_per_supported": round(total_tokens / supported, 1) if supported else None,
        "wall_time_s": round(report["wall_time_s"], 2),
    }


def eval_budget_sweep_remote(
    label: str,
    checkpoint_path: str,
    base_override: str,
    budgets: list[int],
    seed: int,
) -> bytes:
    import sys as _sys  # noqa: PLC0415

    _sys.path.insert(0, "/workspace/project/src")
    _sys.path.insert(0, "/workspace/project/scripts")
    import eval_model  # noqa: PLC0415
    from halo_frugal import eval_agent  # noqa: PLC0415
    from halo_frugal.checkpoint_completer import CheckpointCompleter  # noqa: PLC0415

    completer = CheckpointCompleter(
        checkpoint_path,
        base_checkpoint=base_override or checkpoint_path,
        local_only=True,
    )
    rows: list[dict] = []
    try:
        for budget in budgets:
            eval_agent.MAX_ROUNDS = int(budget)
            report = eval_model.score_split(
                rows_path=Path("/fresh/val.jsonl"),
                index_dir=Path("/fresh/index/val"),
                checkpoint=checkpoint_path,
                seed=seed,
                completer=completer,
            )
            hardware = completer.hardware()
            summary = summarize_pareto_report(label, budget, seed, hardware, report)
            rows.append(summary)
            print(
                f"[{label}] max_rounds={budget}: sel3={summary['sel3_mean']:.4f} all5={summary['all5_mean']:.4f} "
                f"tok={summary['total_tokens']} calls={summary['tool_calls']} "
                f"sup={summary['supported_answers']} tlim={summary['turn_limit_hits']} "
                f"wall={summary['wall_time_s']:.1f}s",
                flush=True,
            )
    finally:
        completer.close()
    return gzip.compress(json.dumps(rows).encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-dir", type=Path, default=ROOT / "project/artifacts/fresh_holdout")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--budgets",
        default="2,3,4,6",
        help="comma-separated max_rounds values to sweep",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="label=rel_path under /mnt/halo (default: Ministral base, SFT v1, GRPO v1)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    if not budgets:
        parser.error("--budgets must contain at least one integer")

    if args.candidate:
        specs = []
        for item in args.candidate:
            label, rel = item.split("=", 1)
            specs.append((label.strip(), str(CACHE / rel.strip()), ""))
    else:
        specs = [
            ("base", str(CACHE / MINISTRAL_BASE_REL), ""),
            ("sft_v1", str(CACHE / "halo-frugal/merged/ministral3-sft-v1-step130-merged"), ""),
            ("grpo_v1", str(CACHE / "halo-frugal/merged/ministral3-grpo-v1-step25-merged"), ""),
        ]

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100"))
        .entrypoint([])
        .env({"PYTHONPATH": "/workspace/project/src", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        .add_local_dir(
            ROOT / "project/src/halo_frugal",
            "/workspace/project/src/halo_frugal",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
        .add_local_file(ROOT / "project/scripts/eval_model.py", "/workspace/project/scripts/eval_model.py")
        .add_local_file(args.fresh_dir / "val.jsonl", "/fresh/val.jsonl")
        .add_local_dir(args.fresh_dir / "index/val", "/fresh/index/val")
    )
    app = modal.App("halo-frugal-pareto-eval")
    volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
    fn = app.function(
        image=image,
        gpu="H100",
        volumes={str(CACHE): volume},
        timeout=3600,
        block_network=True,
        serialized=True,
        include_source=False,
    )(eval_budget_sweep_remote)

    with app.run(), ThreadPoolExecutor(max_workers=len(specs)) as pool:
        jobs = [
            pool.submit(fn.remote, label, path, base_ov, budgets, args.seed)
            for label, path, base_ov in specs
        ]
        all_rows = []
        for job in jobs:
            all_rows.extend(json.loads(gzip.decompress(job.result())))

    payload = {
        "split": "fresh_open_holdout_113",
        "seed": args.seed,
        "budgets": budgets,
        "models": [label for label, _, _ in specs],
        "points": all_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(all_rows)} Pareto points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
