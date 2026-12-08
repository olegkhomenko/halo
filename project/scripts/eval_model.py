"""Score a staged checkpoint against a verified validation or final test release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.checkpoint_completer import MAX_NEW_TOKENS, CheckpointCompleter, adapter_base_id  # noqa: E402
from halo_frugal.eval_agent import MAX_ROUNDS, PASSAGE_CHARS, Clock, ModelTurn, run_episode  # noqa: E402
from halo_frugal.eval_agent import OfflineCompleter as OfflineCompleter  # noqa: E402 (legacy model gate fixtures)
from halo_frugal.eval_score import score_dataset  # noqa: E402
from halo_frugal.generate import read_jsonl  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402

Completer = Callable[[list[dict[str, str]], int], ModelTurn]


def pages_from_index(index_dir: Path) -> dict[str, str]:
    documents = json.loads((index_dir / "documents.json").read_text(encoding="utf-8"))
    pages = {item["url"]: item["markdown"] for item in documents}
    if not pages or len(pages) != len(documents):
        raise ValueError("empty index or duplicate document URLs")
    return pages


def score_split(
    *,
    rows_path: Path,
    index_dir: Path,
    checkpoint: str,
    seed: int,
    completer: Completer,
    clock: Clock | None = None,
) -> dict[str, Any]:
    records = read_jsonl(rows_path)
    if not records or len({record["id"] for record in records}) != len(records):
        raise ValueError(f"missing, empty or duplicate evaluation rows in {rows_path}")
    pages = pages_from_index(index_dir)
    outputs = {}
    for record in records:
        episode = run_episode(index_dir, record["question"], completer, seed=seed, clock=clock)
        outputs[record["id"]] = episode.as_output()
    return score_dataset(records, outputs, pages, seed=seed, checkpoint=checkpoint)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_inputs(manifest_path: Path, split: str) -> tuple[Path, Path, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profiles = {"finalization", "validation-draft"} if split == "val" else {"finalization"}
    if manifest["profile"] not in profiles:
        raise ValueError(f"release profile {manifest['profile']!r} cannot score {split}")
    root = manifest_path.parent
    rows_name = f"{split}.jsonl"
    index_name = f"index/{split}"
    files = [rows_name, *(f"{index_name}/{name}.json" for name in ("documents", "bm25", "hybrid"))]
    digests = {}
    for name in files:
        digest = file_digest(root / name)
        if digest != manifest["files"].get(name):
            raise ValueError(f"release digest mismatch for {name}")
        digests[name] = digest
    records = read_jsonl(root / rows_name)
    declared = manifest["splits"][split]
    sites = {record["site"] for record in records}
    if not records or len(records) != declared["rows"] or sites != set(declared["sites"]):
        raise ValueError(f"{split} row count or sites disagree with release manifest")
    matrix = load_matrix()
    allowed = {slot.site for slot in matrix.slots if slot.split == split} - {slot.site for slot in matrix.gate_slots()}
    if not sites <= allowed or any(record["split"] != split for record in records):
        raise ValueError(f"{split} contains rows from an ineligible site or split")
    return root / rows_name, root / index_name, {
        "release_manifest_sha256": file_digest(manifest_path),
        "release_profile": manifest["profile"],
        "input_digests": digests,
        "base_model": manifest["base_model"],
    }


def staged_model(checkpoint: Path, explicit_base: Path | None, expected: dict) -> tuple[Path, dict]:
    checkpoint = checkpoint.resolve(strict=True)
    adapter = (checkpoint / "adapter_config.json").is_file()
    if adapter:
        if explicit_base is None or adapter_base_id(str(checkpoint)) != expected["id"]:
            raise ValueError("adapter requires --base-checkpoint and must name the frozen base model")
        base = explicit_base.resolve(strict=True)
    else:
        if explicit_base is not None:
            raise ValueError("--base-checkpoint is only valid for a staged PEFT adapter")
        base = checkpoint
    if base.parent.name != "snapshots" or base.name != expected["revision"] or not (base / "config.json").is_file():
        raise ValueError(f"base must be staged at snapshots/{expected['revision']} with its model configuration")
    identity = {"checkpoint_path": str(checkpoint), "kind": "adapter" if adapter else "base"}
    if adapter:
        weights = sorted(checkpoint.glob("adapter_model*.safetensors")) or sorted(checkpoint.glob("adapter_model*.bin"))
        if not weights:
            raise ValueError("missing staged PEFT adapter weights")
        identity["adapter_sha256"] = {p.name: file_digest(p) for p in [checkpoint / "adapter_config.json", *weights]}
        if checkpoint.parent.name == "snapshots":
            identity["adapter_revision"] = checkpoint.name
    return base, identity


def main(
    argv: list[str] | None = None,
    *,
    completer: Completer | None = None,
    clock: Clock | None = None,
    report_dir: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--release", type=Path, help="Path to the assembled release manifest.")
    parser.add_argument("--rows", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--index", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--secondary-judge", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    chosen = completer
    try:
        if args.split not in ("val", "test"):
            raise ValueError("choose val or test")
        if args.secondary_judge:
            raise ValueError("external judges are disabled for frozen split evaluation")
        destination = args.output_dir or report_dir
        if destination is None:
            raise ValueError("supply an --output-dir for seed reports")
        metadata = {}
        if args.release:
            if args.rows or args.index:
                raise ValueError("the manifest supplies the rows and index for release scoring")
            rows, index, metadata = release_inputs(args.release, args.split)
            name = f"{args.split}-{Path(args.checkpoint).name}-seed{args.seed}.json"
        elif completer is not None and args.rows and args.index:
            rows, index = args.rows, args.index
            if any(row["split"] != args.split for row in read_jsonl(rows)):
                raise ValueError(f"expected {args.split} rows")
            name = f"{args.checkpoint.replace('/', '__')}-seed{args.seed}.json"
        else:
            raise ValueError("supply --release for checkpoint evaluation")
        if chosen is None:
            base, identity = staged_model(Path(args.checkpoint), args.base_checkpoint, metadata["base_model"])
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
            chosen = CheckpointCompleter(args.checkpoint, base_checkpoint=str(base), local_only=True)
            metadata["model_artifact"] = identity
        report = score_split(rows_path=rows, index_dir=index, checkpoint=args.checkpoint, seed=args.seed,
                             completer=chosen, clock=clock)
        if completer is None:
            metadata["hardware"] = chosen.hardware()
            chosen.close()
        metadata["scorer_sha256"] = {
            path.name: file_digest(path)
            for path in (Path(__file__), *(ROOT / "project" / "src" / "halo_frugal" / f"{module}.py"
                         for module in ("checkpoint_completer", "eval_agent", "eval_score", "index_store")))
        }
        report.update(metadata, split=args.split, decoding={"do_sample": False, "max_new_tokens_per_turn": MAX_NEW_TOKENS,
                      "max_rounds": MAX_ROUNDS, "passage_characters": PASSAGE_CHARS, "token_unit": "generated_tokens"})
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / name
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination, delete=False) as tmp:
            json.dump(report, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(path)
        print(json.dumps({"report": str(path), "checkpoint": args.checkpoint, "seed": args.seed,
                          "metrics": report["metrics"], "total_tokens": report["total_tokens"],
                          "tool_calls": report["tool_calls"]}, indent=2))
        return 0
    except (OSError, KeyError, ValueError) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
