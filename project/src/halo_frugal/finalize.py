"""Assemble a verified documentation release from protected and staged inputs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from halo_frugal.clean import FINALIZATION_TEST_SITES, FINALIZATION_VALIDATION_SITES, finalization_pages
from halo_frugal.collect import load_saved_pages
from halo_frugal.generate import read_jsonl, write_jsonl
from halo_frugal.index_store import build_index
from halo_frugal.sites import Matrix, storage_dir
from halo_frugal.verify import (
    NEAR_DUPLICATE_JACCARD,
    jaccard_estimate,
    minhash_signature,
    normalize_question,
    verify_record,
)

BASE_MODEL = {
    "id": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
}
PROTECTED = {
    "dataset/train.jsonl": "29ab1ee38ee17eb74a8b541d303f3f174be6da16e9dadb9a37a3912f046058cc",
    "dataset/sft_warmup.jsonl": "a66e868ff94a5a8e267d0d5c96f58b737489fdc7df269c4506a7cf27a2b5befb",
    "eval/slice/sglang.jsonl": "db7436cb41e55ac6402dc5859f293fb7f090958062c1219cbd4f8a5208f35681",
    "index/sglang/documents.json": "b930baa652115a5702531f2f162fdbfcd5a7f10321c6baada92b2580ae110c59",
    "model_gate/sample.jsonl": "48cf2bef145baa9a9326984e6fc823db8f3e7e3921f903e58fb4e77b912ab518",
}
TRAIN_SITES = ("stripe", "duckdb", "fastapi", "uv", "cloudflare-workers", "adapty", "amplitude", "neon")
EXCLUSIONS = {
    "vllm": "pilot only",
    "modal": "question quota shortfall",
    "firecrawl": "question quota shortfall",
    "ollama": "thin or duplicate documentation paths",
    "paddle": "thin or duplicate documentation paths",
    "supabase": "duplicate documentation paths and saved error page",
}
Record = dict[str, Any]


class QuestionSet:
    """Match questions by normalized text or the existing MinHash threshold."""

    def __init__(self, rows: list[Record]) -> None:
        self.rows: dict[str, tuple[Record, str, tuple[int, ...]]] = {}
        for row in rows:
            self.add(row)

    def add(self, row: Record) -> None:
        self.rows[row["id"]] = (row, normalize_question(row["question"]), minhash_signature(row["question"]))

    def overlap(self, row: Record) -> Record | None:
        normalized = normalize_question(row["question"])
        signature = minhash_signature(row["question"])
        for prior, text, prior_signature in self.rows.values():
            score = 1.0 if text == normalized or row["id"] == prior["id"] else jaccard_estimate(signature, prior_signature)
            if score >= NEAR_DUPLICATE_JACCARD:
                return {
                    "removed_id": row["id"], "removed_site": row["site"], "removed_split": row["split"],
                    "kept_id": prior["id"], "kept_site": prior["site"], "kept_split": prior["split"],
                    "similarity": score,
                }
        return None


def select_site(
    candidates: list[Record], pages: dict[str, str], protected: QuestionSet, quotas: dict[str, int]
) -> tuple[list[Record], dict[str, int], list[Record]]:
    """Verify and deduplicate a site before committing its questions to a split."""
    local = QuestionSet([])
    selected: list[Record] = []
    counts = dict.fromkeys(quotas, 0)
    rejections = []
    for row in sorted(candidates, key=lambda record: record["id"]):
        verify_record(row, pages)
        if overlap := protected.overlap(row) or local.overlap(row):
            rejections.append(overlap)
            continue
        kind = row["question_type"]
        if counts[kind] >= quotas[kind]:
            continue
        counts[kind] += 1
        selected.append(row)
        local.add(row)
    return (selected if counts == quotas else []), counts, rejections


def _read_protected(artifacts: Path) -> dict[str, bytes]:
    files = {}
    for name, digest in PROTECTED.items():
        source = artifacts / name
        contents = source.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"protected input changed: {source}")
        files[name] = contents
    return files


def _records(contents: bytes) -> list[Record]:
    return [json.loads(line) for line in contents.splitlines() if line.strip()]


def _pages_by_url(documents: list[Record]) -> dict[str, str]:
    return {row["url"]: row["markdown"] for row in documents}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_release(
    *,
    destination: Path,
    profile: str,
    rows: dict[str, list[Record]],
    documents: dict[str, list[Record]],
    inputs: dict[str, bytes],
    inventory: list[Record],
    rejections: list[Record],
) -> Record:
    """Stage all payload files and publish the directory only after they are complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".finalization-", dir=destination.parent) as temp:
        staging = Path(temp) / "release"
        staging.mkdir()
        for split, records in rows.items():
            write_jsonl(staging / f"{split}.jsonl", records)
            build_index(documents[split], staging / "index" / split)
        for name, contents in inputs.items():
            (staging / name).write_bytes(contents)
        _write_json(staging / "inventory.json", inventory)
        _write_json(staging / "rejections.json", rejections)
        files = {p.relative_to(staging).as_posix(): _digest(p) for p in sorted(staging.rglob("*")) if p.is_file()}
        manifest = {
            "profile": profile,
            "base_model": BASE_MODEL,
            "splits": {split: {"sites": sorted({r["site"] for r in records}), "rows": len(records)}
                       for split, records in rows.items()},
            "files": files,
        }
        _write_json(staging / "manifest.json", manifest)
        if destination.exists():
            existing = destination / "manifest.json"
            if existing.is_file() and existing.read_bytes() == (staging / "manifest.json").read_bytes() and all(
                (destination / name).is_file() and _digest(destination / name) == digest
                for name, digest in files.items()
            ):
                return manifest
            raise ValueError(f"release already exists with different contents: {destination}")
        staging.rename(destination)
    return manifest


def _build_inventory(matrix: Matrix, raw_root: Path) -> tuple[dict[str, Record], dict[str, list[Record]]]:
    inventory = {}
    eligible = {}
    for slot in matrix.slots:
        primary = load_saved_pages(storage_dir(raw_root, slot, backup=False))
        backup = load_saved_pages(storage_dir(raw_root, slot, backup=True))
        pages = finalization_pages(primary, slot, matrix) if slot.site in (
            *FINALIZATION_VALIDATION_SITES, *FINALIZATION_TEST_SITES
        ) else [page for page in primary if page.kept]
        eligible[slot.site] = [
            {"url": page.url, "markdown": page.markdown, "fetched_at": page.fetched_at, "site": slot.site}
            for page in pages
        ]
        inventory[slot.site] = {
            "site": slot.site, "domain": slot.domain, "split": slot.split, "source_url": slot.root_url,
            "saved_pages": len(primary), "backup_pages_excluded": len(backup), "eligible_pages": len(pages),
            "crawl_latest": max((page.fetched_at for page in primary), default=None),
            "status": "excluded" if slot.site in EXCLUSIONS else "pending",
            "reason": EXCLUSIONS.get(slot.site) or ("no cached primary pages" if not primary else None),
            "accepted": {},
        }
    return inventory, eligible


def _verify_baseline(
    train: list[Record], sglang: list[Record], gate: list[Record],
    val_documents: list[Record], eligible: dict[str, list[Record]]
) -> None:
    if Counter(r["site"] for r in train) != dict.fromkeys(TRAIN_SITES, 20):
        raise ValueError("training freeze requires 20 rows from each of the eight sites")
    if len(sglang) != 11 or {r["site"] for r in sglang} != {"sglang"}:
        raise ValueError("the validation freeze requires the original 11 SGLang rows")
    if len(gate) != 20 or {r["site"] for r in gate} != {"tgi", "ray"}:
        raise ValueError("the model-choice archive requires the original 20 TGI/Ray rows")
    corpus = {site: _pages_by_url(docs) for site, docs in eligible.items()}
    corpus["sglang"] = _pages_by_url(val_documents)
    protected = QuestionSet([])
    for row in (*train, *sglang, *gate):
        verify_record(row, corpus[row["site"]])
        if overlap := protected.overlap(row):
            raise ValueError(f"protected record {row['id']} overlaps {overlap['kept_id']}")
        protected.add(row)


def assemble(
    *, matrix: Matrix, raw_root: Path, artifacts: Path, staged: Path, destination: Path, validation_draft: bool
) -> Record:
    """Check protected inputs and finalize site quotas without using backup providers."""
    inputs = _read_protected(artifacts)
    train = _records(inputs["dataset/train.jsonl"])
    sglang = _records(inputs["eval/slice/sglang.jsonl"])
    gate = _records(inputs["model_gate/sample.jsonl"])
    val_docs = json.loads(inputs["index/sglang/documents.json"])
    inventory, eligible = _build_inventory(matrix, raw_root)
    _verify_baseline(train, sglang, gate, val_docs, eligible)
    accepted = QuestionSet([*train, *sglang, *gate])
    rows = {"val": list(sglang)} if validation_draft else {"train": train, "val": list(sglang), "test": []}
    documents = {"val": val_docs}
    if not validation_draft:
        documents["test"] = []
        documents["train"] = [page for site in TRAIN_SITES for page in eligible[site]]
    for row in (*train, *sglang, *gate):
        entry = inventory[row["site"]]
        entry["status"] = "model-choice" if row["site"] in ("tgi", "ray") else "accepted"
        kind = row["question_type"]
        entry["accepted"][kind] = entry["accepted"].get(kind, 0) + 1

    rejections: list[Record] = []
    splits = (("val", FINALIZATION_VALIDATION_SITES),) if validation_draft else (
        ("test", FINALIZATION_TEST_SITES), ("val", FINALIZATION_VALIDATION_SITES)
    )
    for split, sites in splits:
        for site in sites:
            entry = inventory[site]
            candidate_file = staged / f"{site}.jsonl"
            if len(eligible[site]) < matrix.min_kept_pages:
                entry.update(status="excluded", reason="too few eligible pages from the named source")
                continue
            if not candidate_file.is_file():
                if validation_draft:
                    continue
                raise ValueError(f"missing staged candidates for eligible {split} site {site}")
            candidates = read_jsonl(candidate_file)
            if any(row.get("site") != site or row.get("split") != split or row.get("domain") != entry["domain"]
                   for row in candidates):
                raise ValueError(f"staged file has wrong source or split: {candidate_file}")
            kept, counts, overlaps = select_site(candidates, _pages_by_url(eligible[site]), accepted, matrix.pilot_quotas)
            rejections.extend(overlaps)
            entry["accepted"] = counts
            if not kept:
                entry.update(status="excluded", reason="question quota shortfall after verification and deduplication")
                continue
            entry.update(status="accepted", reason=None)
            for row in kept:
                accepted.add(row)
            rows[split].extend(kept)
            documents[split].extend(eligible[site])

    if not validation_draft and (len(rows["val"]) == len(sglang) or not rows["test"]):
        raise ValueError("finalization needs one qualifying new validation site and a nonempty public score set")
    preserved = {} if validation_draft else {
        "train.jsonl": inputs["dataset/train.jsonl"],
        "sft_warmup.jsonl": inputs["dataset/sft_warmup.jsonl"],
    }
    return write_release(
        destination=destination, profile="validation-draft" if validation_draft else "finalization", rows=rows,
        documents=documents, inputs=preserved, inventory=list(inventory.values()), rejections=rejections,
    )
