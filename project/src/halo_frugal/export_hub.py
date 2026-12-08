"""Private Hub upload and the dataset card. The pilot directory is not an input."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from halo_frugal.clean import FINALIZATION_TEST_SITES, FINALIZATION_VALIDATION_SITES
from halo_frugal.finalize import BASE_MODEL, PROTECTED, TRAIN_SITES
from halo_frugal.generate import locked_hub_id, read_jsonl
from halo_frugal.verify import RecordCheckError, dedupe_across_splits, verify_record

ROW_BOUNDS = {"train": (2000, 3500), "val": (400, 600), "test": (400, 600)}
RECORD_FIELDS = (
    "id",
    "domain",
    "site",
    "split",
    "question_type",
    "question",
    "answer",
    "required_facts",
    "gold_urls",
    "gold_quotes",
    "is_answerable",
)
Uploader = Callable[..., None]


def render_card(
    *,
    sites: list[str],
    splits: list[str],
    model_id: str | None,
) -> str:
    site_lines = "\n".join(f"- {site}" for site in sites) or "- none"
    split_lines = "\n".join(f"- {split}" for split in splits)
    field_lines = "\n".join(f"- {name}" for name in RECORD_FIELDS)
    model_line = model_id if model_id else "The Hub model id is not locked yet."
    return (
        "# Halo frugal documentation questions\n\n"
        "This dataset is for the White Circle Halo Competition.\n\n"
        "## Sites\n\n"
        f"{site_lines}\n\n"
        "## Splits\n\n"
        f"{split_lines}\n\n"
        "## Record fields\n\n"
        f"{field_lines}\n\n"
        "## Model\n\n"
        f"{model_line}\n"
    )


def gate_failures(
    records_by_split: dict[str, list[dict[str, Any]]],
    pages_by_url: dict[str, str],
) -> list[str]:
    """Name the first failing quotation, duplicate, or row-count gate."""
    failures: list[str] = []
    for split in ("train", "val", "test"):
        for record in records_by_split.get(split, []):
            try:
                verify_record(record, pages_by_url)
            except RecordCheckError as exc:
                failures.append(f"quotation: {exc}")
    combined = [record for split in ("train", "val", "test") for record in records_by_split.get(split, [])]
    _kept, removals = dedupe_across_splits(combined)
    for removal in removals:
        failures.append(
            "duplicate: "
            f"{removal['removed_id']} ({removal['removed_split']}) "
            f"near-duplicates {removal['kept_id']} ({removal['kept_split']})"
        )
    for split, (low, high) in ROW_BOUNDS.items():
        count = len(records_by_split.get(split, []))
        if count < low or count > high:
            failures.append(f"row-count: {split} has {count}, need {low} to {high}")
    return failures


def upload_private(
    *,
    repo: str,
    files: dict[str, str],
    card: str,
    token: str,
    public: bool,
    uploader: Uploader | None = None,
) -> None:
    """Upload JSONL splits and the card. The repo stays private unless `public` is set."""
    if uploader is not None:
        uploader(repo=repo, files=files, card=card, private=not public, token=token)
        return
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=token)
    api.create_repo(repo, private=not public, repo_type="dataset", exist_ok=True)
    for name, text in files.items():
        api.upload_file(
            path_or_fileobj=text.encode("utf-8"),
            path_in_repo=name,
            repo_id=repo,
            repo_type="dataset",
        )
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
    )


def export_dataset(
    *,
    records_by_split: dict[str, list[dict[str, Any]]],
    pages_by_url: dict[str, str],
    repo: str,
    token: str,
    public: bool,
    artifacts_root: Path,
    file_texts: dict[str, str],
    uploader: Uploader | None = None,
) -> tuple[int, str]:
    failures = gate_failures(records_by_split, pages_by_url)
    if failures:
        return 1, failures[0]
    sites = sorted({record["site"] for rows in records_by_split.values() for record in rows})
    card = render_card(
        sites=sites,
        splits=[split for split in ("train", "val", "test") if split in records_by_split],
        model_id=locked_hub_id(artifacts_root),
    )
    upload_private(
        repo=repo,
        files=file_texts,
        card=card,
        token=token,
        public=public,
        uploader=uploader,
    )
    receipt = {
        "repo": repo,
        "private": not public,
        "files": sorted(file_texts),
    }
    destination = artifacts_root / "export" / "receipt.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0, f"uploaded {repo} ({'public' if public else 'private'})"


def verify_release(manifest_path: Path) -> dict:
    """Verify the finalizer's complete payload and the split identities before consuming it."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("profile") != "finalization":
        raise ValueError("a completed finalization release is required")
    if manifest.get("base_model") != BASE_MODEL:
        raise ValueError("release must name the frozen base model and revision")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest.files must map release paths to SHA-256 digests")
    splits = ("train", "val", "test")
    required = {"inventory.json", "rejections.json", "sft_warmup.jsonl", *(f"{split}.jsonl" for split in splits)}
    for split in splits:
        required.update(f"index/{split}/{piece}.json" for piece in ("documents", "bm25", "hybrid"))
    if required - files.keys():
        raise ValueError(f"release is missing {sorted(required - files.keys())}")
    root = manifest_path.parent.resolve()
    for name, digest in files.items():
        path = root / name
        if (not name or Path(name).as_posix() != name or Path(name).is_absolute()
                or any(part.startswith(".") for part in Path(name).parts) or not path.resolve().is_relative_to(root)
                or name in {"README.md", "manifest.json"}):
            raise ValueError(f"invalid release path {name!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"invalid SHA-256 digest for {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    for name in ("train.jsonl", "sft_warmup.jsonl"):
        if files[name] != PROTECTED[f"dataset/{name}"]:
            raise ValueError(f"{name} differs from the frozen training input")
    for split in splits:
        rows = read_jsonl(root / f"{split}.jsonl")
        summary = manifest.get("splits", {}).get(split, {})
        if not rows or len(rows) != summary.get("rows") or (split == "train" and len(rows) != 160):
            raise ValueError(f"row-count mismatch for {split}")
        counts = Counter(row["site"] for row in rows)
        if split == "train":
            valid = set(counts) == set(TRAIN_SITES)
        elif split == "val":
            valid = counts.get("sglang") == 11 and len(counts) > 1 and set(counts) <= {*FINALIZATION_VALIDATION_SITES, "sglang"}
        else:
            valid = set(counts) <= set(FINALIZATION_TEST_SITES)
        if not valid or any(count != 20 for site, count in counts.items() if site != "sglang"):
            raise ValueError(f"finalization site quota mismatch for {split}")
        if set(summary.get("sites", [])) != set(counts):
            raise ValueError(f"site mismatch for {split}")
    return manifest


def verify_source_rights(root: Path, rights: dict) -> None:
    """Require a documented redistribution basis for each origin in the bundled corpora."""
    origins = set()
    for split in ("train", "val", "test"):
        corpus = root / "index" / split / "documents.json"
        for page in json.loads(corpus.read_text(encoding="utf-8")):
            url = urlsplit(page["url"])
            if url.scheme not in {"http", "https"} or not url.netloc:
                raise ValueError(f"invalid corpus URL in {split}")
            origins.add(f"{url.scheme}://{url.netloc.lower()}")
    for origin in sorted(origins):
        entry = rights.get(origin) if isinstance(rights, dict) else None
        for key in ("source_version", "license", "redistribution_evidence"):
            value = entry.get(key) if isinstance(entry, dict) else None
            if not isinstance(value, str) or value.strip().lower() in {
                "", "tbd", "unknown", "pending", "n/a", "none", "unverified", "noassertion",
            }:
                raise ValueError(f"document {key} for {origin} before exporting the corpus")


def export_release(*, repo: str, manifest_path: Path, rights_path: Path, token: str, public: bool) -> str:
    """Publish the verified release as one Hub commit and return its immutable revision."""
    release = verify_release(manifest_path)
    root = manifest_path.parent
    rights_text = rights_path.read_bytes()
    rights = json.loads(rights_text)
    verify_source_rights(root, rights)
    names = release["files"]
    if "source-rights.json" in names and hashlib.sha256(rights_text).hexdigest() != names["source-rights.json"]:
        raise ValueError("source rights do not match the release manifest")
    release["files"] = {**names, "source-rights.json": hashlib.sha256(rights_text).hexdigest()}
    model_name = release["base_model"]["id"]
    sites = sorted({site for split in release["splits"].values() for site in split["sites"]})
    card = render_card(sites=sites, splits=["train", "val", "test"], model_id=model_name)
    card += ("\n## Source versions and redistribution\n\n"
             "The source licenses, versions, and redistribution evidence for the indexed origins "
             "are recorded in [source-rights.json](source-rights.json). "
             "[manifest.json](manifest.json) records the SHA-256 digest of each release file.\n")
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

    api = HfApi(token=token)
    api.create_repo(repo, private=not public, repo_type="dataset", exist_ok=True)
    info = api.dataset_info(repo)
    if info.private != (not public):
        raise ValueError("destination visibility differs from the requested export visibility")
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=root / name)
                  for name in sorted(names) if name != "source-rights.json"]
    for name, payload in {
        "source-rights.json": rights_text,
        "manifest.json": (json.dumps(release, indent=2, sort_keys=True) + "\n").encode(),
        "README.md": card.encode(),
    }.items():
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=payload))
    result = api.create_commit(repo_id=repo, repo_type="dataset", operations=operations,
                               parent_commit=info.sha, commit_message="Publish verified documentation dataset release")
    return result.oid
