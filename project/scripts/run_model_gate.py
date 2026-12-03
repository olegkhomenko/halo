"""Zero-shot gate for Qwen/Qwen3-4B and Qwen/Qwen3.5-4B. Does not edit the submission."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import collect_role, load_manifest, save_manifest  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    ChatCompletionsClient,
    active_directory,
    generate_site,
    load_kept_pages,
    read_jsonl,
    write_jsonl,
)
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.model_gate import (  # noqa: E402
    CANDIDATE_MODELS,
    apply_smoke,
    choose,
    judge_smoke_log,
    quota_plan,
    refuse_overlap,
    view_for_selector,
    write_decision,
)
from halo_frugal.sites import ARTIFACTS_ROOT, RAW_ROOT, Matrix, load_matrix  # noqa: E402

GATE_PROMPT_VERSION = "gate-1"


def _load_eval_command():
    path = Path(__file__).with_name("eval_model.py")
    spec = importlib.util.spec_from_file_location("halo_frugal_eval_model", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("eval_model.py is missing")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_eval_command = _load_eval_command()


def decide(
    reports: list[dict[str, Any]],
    *,
    sample: list[dict[str, Any]] | None = None,
    existing: list[dict[str, Any]] | None = None,
    smoke: dict[str, Any] | None = None,
    smoke_log: str | None = None,
) -> dict[str, Any]:
    if sample is not None:
        refusal = refuse_overlap(sample, existing or [])
        if refusal is not None:
            return refusal
    verdict = smoke
    if smoke_log is not None:
        verdict = judge_smoke_log(smoke_log)
    return apply_smoke(choose(reports), verdict)


def _published_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in ("train", "val"):
        rows.extend(read_jsonl(dataset_dir / f"{name}.jsonl"))
    return rows


def _snapshot(dataset_dir: Path) -> dict[str, bytes | None]:
    found: dict[str, bytes | None] = {}
    for name in ("train", "val", "test"):
        path = dataset_dir / f"{name}.jsonl"
        found[name] = path.read_bytes() if path.is_file() else None
    return found


def _require_same_splits(before: dict[str, bytes | None], dataset_dir: Path) -> None:
    after = _snapshot(dataset_dir)
    if after != before:
        raise RuntimeError("the model gate changed a published split")


def _index_pages(raw_root: Path, matrix: Matrix) -> list[dict[str, str]]:
    manifest_path = raw_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"sites": []}
    pages: list[dict[str, str]] = []
    for slot in matrix.gate_slots():
        for page in load_kept_pages(active_directory(raw_root, manifest, slot)):
            pages.append({"url": page.url, "markdown": page.markdown})
    return pages


def collect_gate_sample(
    *,
    matrix: Matrix,
    raw_root: Path,
    artifacts: Path,
    client: Any,
    writer: ChatCompletionsClient,
    seed: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Collect the two gate sites at the page cap and write the 20-row sample."""
    dataset_dir = artifacts / "dataset"
    before = _snapshot(dataset_dir)
    manifest = load_manifest(raw_root, matrix)
    records: list[dict[str, Any]] = []
    pages_for_index: list[dict[str, str]] = []
    problems: list[str] = []
    for slot, quotas in quota_plan(matrix.gate_slots()):
        entry, pages = collect_role(
            manifest=manifest,
            matrix=matrix,
            slot=slot,
            raw_root=raw_root,
            client=client,
            role="primary",
            root_url=slot.root_url,
            page_limit=matrix.gate_page_limit,
        )
        kept = [page for page in pages if page.kept]
        if not kept:
            problems.append(f"{slot.site}: no kept pages under the gate page cap")
            continue
        entry["active"] = True
        save_manifest(raw_root, manifest)
        chosen, notes = generate_site(
            slot=slot,
            pages=kept,
            quotas=quotas,
            seed=seed,
            client=writer,
            cache_dir=artifacts / "writer_cache",
            prompt_version=GATE_PROMPT_VERSION,
        )
        if len(chosen) != sum(quotas.values()):
            detail = "; ".join(notes) if notes else f"wrote {len(chosen)} of {sum(quotas.values())}"
            problems.append(f"{slot.site}: {detail}")
        records.extend(chosen)
        pages_for_index.extend({"url": page.url, "markdown": page.markdown} for page in kept)
    _require_same_splits(before, dataset_dir)
    gate_dir = artifacts / "model_gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    if problems:
        (gate_dir / "shortfall.json").write_text(
            json.dumps({"problems": problems}, indent=2) + "\n",
            encoding="utf-8",
        )
        write_decision(
            gate_dir / "decision.json",
            {
                "candidates": [],
                "winner": None,
                "locked": False,
                "model": None,
                "reason": "gate sample shortfall",
                "problems": problems,
                "smoke": None,
            },
        )
        print("gate sample shortfall", file=sys.stderr)
        return 1, []
    write_jsonl(gate_dir / "sample.jsonl", records)
    build_index(pages_for_index, gate_dir / "index")
    return 0, records


def score_candidates(
    *,
    sample_path: Path,
    index_dir: Path,
    seed: int,
    report_dir: Path,
) -> list[dict[str, Any]]:
    """Score both Hub ids with eval_model.py. The stand-in opens no socket and loads no weights."""
    reports = []
    for model in CANDIDATE_MODELS:
        code = _eval_command.main(
            [
                "--split",
                "test",
                "--index",
                str(index_dir),
                "--rows",
                str(sample_path),
                "--checkpoint",
                model,
                "--seed",
                str(seed),
            ],
            completer=_eval_command.OfflineCompleter(),
            report_dir=report_dir,
        )
        if code != 0:
            raise RuntimeError(f"eval_model.py exited {code} for {model}")
        safe = model.replace("/", "__")
        path = report_dir / f"{safe}-seed{seed}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        reports.append(view_for_selector(report))
    return reports


def _read_smoke_log(raw: str) -> str:
    path = Path(raw)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return raw


def main(
    argv: list[str] | None = None,
    *,
    reports: list[dict[str, Any]] | None = None,
    sample: list[dict[str, Any]] | None = None,
    existing: list[dict[str, Any]] | None = None,
    smoke: dict[str, Any] | None = None,
    smoke_log: str | None = None,
    artifacts_root: Path | None = None,
    raw_root: Path | None = None,
    client: Any = None,
    writer: ChatCompletionsClient | None = None,
    matrix: Matrix | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Choose an instruct base model on the 20-row gate sample.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-log", default="")
    args = parser.parse_args(argv)
    artifacts = artifacts_root or ARTIFACTS_ROOT
    destination = artifacts / "model_gate" / "decision.json"
    if reports is not None:
        decision = decide(
            reports,
            sample=sample,
            existing=existing,
            smoke=smoke,
            smoke_log=smoke_log,
        )
        write_decision(destination, decision)
        if decision.get("reason"):
            print(decision["reason"], file=sys.stderr if not decision.get("locked") else sys.stdout)
        return 0 if decision.get("locked") else 1
    if smoke_log is None and args.smoke_log:
        smoke_log = _read_smoke_log(args.smoke_log)
    chosen_matrix = matrix or load_matrix()
    source = raw_root or RAW_ROOT
    sample_path = artifacts / "model_gate" / "sample.jsonl"
    dataset_dir = artifacts / "dataset"
    before = _snapshot(dataset_dir)
    if not sample_path.is_file():
        if client is None:
            print(
                "the gate sample is not scored in this invocation; "
                f"candidates are {', '.join(CANDIDATE_MODELS)}",
                file=sys.stderr,
            )
            return 1
        if writer is None:
            print("a writer client is required to build the gate sample", file=sys.stderr)
            return 1
        code, _records = collect_gate_sample(
            matrix=chosen_matrix,
            raw_root=source,
            artifacts=artifacts,
            client=client,
            writer=writer,
            seed=args.seed,
        )
        if code != 0:
            return code
    if not sample_path.is_file():
        print("the gate sample was not written", file=sys.stderr)
        return 1
    index_dir = artifacts / "model_gate" / "index"
    if not (index_dir / "documents.json").is_file():
        pages = _index_pages(source, chosen_matrix)
        if not pages:
            print("the gate index has no kept pages", file=sys.stderr)
            return 1
        build_index(pages, index_dir)
    rows = read_jsonl(sample_path)
    protected = existing if existing is not None else _published_rows(dataset_dir)
    refusal = refuse_overlap(rows, protected)
    if refusal is not None:
        write_decision(destination, refusal)
        print(refusal["reason"], file=sys.stderr)
        return 1
    try:
        scored = score_candidates(
            sample_path=sample_path,
            index_dir=index_dir,
            seed=args.seed,
            report_dir=artifacts / "model_gate",
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    decision = decide(scored, sample=rows, existing=protected, smoke=smoke, smoke_log=smoke_log)
    _require_same_splits(before, dataset_dir)
    write_decision(destination, decision)
    if decision.get("reason"):
        print(decision["reason"], file=sys.stderr if not decision.get("locked") else sys.stdout)
    return 0 if decision.get("locked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
