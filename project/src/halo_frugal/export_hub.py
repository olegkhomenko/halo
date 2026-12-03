"""Private Hub upload and the dataset card. The pilot directory is not an input."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from halo_frugal.generate import locked_hub_id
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
    from huggingface_hub import HfApi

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
