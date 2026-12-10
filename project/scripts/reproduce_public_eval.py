"""Single-command public evaluator for Halo-Frugal (zero installs, outputs outside repo tree).

Evaluates any HuggingFace model ID (or local checkpoint) on the 113-row 100% open-licensed
zero-Kimi Mistral holdout (`okkkk3/halo-frugal-open-docs`, eval/fresh_holdout).

Usage inside the public Halo 1.3.0 Docker image (1 GPU):
  # Score one model (finetune.eval_command mode):
  python project/scripts/reproduce_public_eval.py --checkpoint okkkk3/halo-frugal-ministral3-8b-grpo-v1 --seed 0

  # Score base vs trained side-by-side (run.command mode):
  python project/scripts/reproduce_public_eval.py --compare-base --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))
sys.path.insert(0, str(ROOT / "project" / "scripts"))

DEFAULT_BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_BASE_REV = "fb3313d27dd71163eb24636a1845883489b542f2"
DEFAULT_CANDIDATE = "okkkk3/halo-frugal-ministral3-8b-grpo-v1"
DEFAULT_DATASET_REPO = "okkkk3/halo-frugal-open-docs"


def _resolve_eval_dir(dataset_repo: str, local_dir: Path | None, cache_dir: Path) -> Path:
    if local_dir is not None and (local_dir / "val.jsonl").is_file() and (local_dir / "index/val/documents.json").is_file():
        return local_dir
    repo_local = ROOT / "project/artifacts/fresh_holdout"
    if (repo_local / "val.jsonl").is_file() and (repo_local / "index/val/documents.json").is_file():
        return repo_local
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    dl = Path(
        snapshot_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            allow_patterns=["eval/fresh_holdout/*"],
            local_dir=str(cache_dir / "dataset"),
        )
    )
    return dl / "eval/fresh_holdout"


def _resolve_model_dir(model_id: str, revision: str | None) -> str:
    p = Path(model_id)
    if p.exists():
        return str(p)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    kwargs = {"repo_id": model_id, "repo_type": "model"}
    if revision:
        kwargs["revision"] = revision
    return snapshot_download(**kwargs)


def _summarize(label: str, model_id: str, seed: int, report: dict) -> dict:
    ex = float(report["exact_parameter"])
    mh = float(report["multi_hop"])
    ab = float(report["abstention_accuracy"])
    ci = float(report["citation_precision"])
    tr = float(report["troubleshooting"])
    sel3 = (ex + mh + ab) / 3.0
    all5 = (ex + mh + ab + ci + tr) / 5.0
    rows = report["per_task"]
    sup = sum(1 for r in rows if r["question_type"] != "abstention" and r.get("supported_urls"))
    tlim = sum(1 for r in rows if r.get("budget_outcome") not in ("completed", "answered"))
    return {
        "label": label,
        "checkpoint": model_id,
        "seed": seed,
        "questions": len(rows),
        "sel3_mean": round(sel3, 6),
        "all5_mean": round(all5, 6),
        "exact_parameter": ex,
        "multi_hop": mh,
        "abstention_accuracy": ab,
        "citation_precision": ci,
        "troubleshooting": tr,
        "total_tokens": int(report["total_tokens"]),
        "tool_calls": int(report["tool_calls"]),
        "malformed_calls": int(report["malformed_calls"]),
        "turn_limit_hits": int(tlim),
        "supported_answers": int(sup),
        "tokens_per_supported": round(report["total_tokens"] / sup, 1) if sup else None,
        "wall_time_s": round(float(report["wall_time_s"]), 2),
    }


def eval_checkpoint(
    label: str,
    model_id: str,
    revision: str | None,
    eval_dir: Path,
    seed: int,
    output_dir: Path,
    local_only: bool = False,
) -> dict:
    import eval_model  # noqa: PLC0415
    from halo_frugal.checkpoint_completer import CheckpointCompleter  # noqa: PLC0415

    model_path = str(model_id) if local_only or Path(model_id).exists() else _resolve_model_dir(model_id, revision)
    completer = CheckpointCompleter(model_path, local_only=True)
    try:
        report = eval_model.score_split(
            rows_path=eval_dir / "val.jsonl",
            index_dir=eval_dir / "index/val",
            checkpoint=model_id,
            seed=seed,
            completer=completer,
        )
        hardware = completer.hardware()
    finally:
        completer.close()

    summary = _summarize(label, model_id, seed, report)
    summary["hardware"] = hardware
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{label}-seed{seed}.json"
    out_file.write_text(json.dumps({"summary": summary, "report": report}, indent=2) + "\n", encoding="utf-8")
    summary["report_path"] = str(out_file)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CANDIDATE, help="HF model repo or local path to evaluate")
    parser.add_argument("--revision", default="", help="Optional HF revision for --checkpoint")
    parser.add_argument("--base-checkpoint", default=DEFAULT_BASE, help="Base HF model for --compare-base")
    parser.add_argument("--base-revision", default=DEFAULT_BASE_REV, help="Pinned base revision for --compare-base")
    parser.add_argument("--compare-base", action="store_true", help="Evaluate both base and --checkpoint on same seed(s)")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--eval-dir", type=Path, default=None, help="Optional local fresh_holdout directory")
    parser.add_argument("--seed", type=int, action="append", default=None, help="Seed(s) to evaluate (default: 0)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "halo-frugal-public-eval",
        help="Output directory (defaults outside the repository tree)",
    )
    args = parser.parse_args(argv)
    seeds = args.seed or [0]

    eval_dir = _resolve_eval_dir(args.dataset_repo, args.eval_dir, args.output_dir)
    results = []
    for seed in seeds:
        if args.compare_base:
            results.append(
                eval_checkpoint("base", args.base_checkpoint, args.base_revision or None, eval_dir, seed, args.output_dir)
            )
        results.append(
            eval_checkpoint("candidate", args.checkpoint, args.revision or None, eval_dir, seed, args.output_dir)
        )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
