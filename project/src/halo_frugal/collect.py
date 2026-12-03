"""Resume-safe collection: map, path filter, scrape, clean, credit cap, backup."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from halo_frugal.clean import apply_site_clean, canonical_url, judge_page, select_urls
from halo_frugal.firecrawl_client import FirecrawlClient, FirecrawlError
from halo_frugal.schema import SavedPage, empty_manifest, utc_now
from halo_frugal.sites import Matrix, Slot, storage_dir

MANIFEST_NAME = "manifest.json"


class CreditCapError(RuntimeError):
    """The next map or scrape would pass the matrix credit cap."""


class SlotBlocked(RuntimeError):
    """A slot kept fewer than the minimum pages and no backup qualified."""


def manifest_path(raw_root: Path) -> Path:
    return raw_root / MANIFEST_NAME


def load_manifest(raw_root: Path, matrix: Matrix) -> dict:
    path = manifest_path(raw_root)
    if not path.is_file():
        return empty_manifest(matrix.budget_credits, matrix.matrix_cap_credits)
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(raw_root: Path, manifest: dict) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_path(raw_root).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_saved_pages(directory: Path) -> list[SavedPage]:
    path = directory / "pages.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [SavedPage.from_json(item) for item in data["pages"]]


def save_saved_pages(directory: Path, pages: list[SavedPage]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"pages": [page.to_json() for page in pages]}
    (directory / "pages.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    page_dir = directory / "pages"
    page_dir.mkdir(exist_ok=True)
    for page in pages:
        if page.kept and page.content_hash:
            (page_dir / f"{page.content_hash}.md").write_text(page.markdown, encoding="utf-8")


def _charge(manifest: dict, attempts: int) -> None:
    if attempts < 1:
        return
    projected = manifest["spent_credits"] + attempts
    if projected > manifest["matrix_cap_credits"] or projected > manifest["budget_credits"]:
        raise CreditCapError(
            "refusing a fetch that would pass the credit cap "
            f"at {manifest['spent_credits']} spent"
        )
    manifest["spent_credits"] = projected


def _guard_one(manifest: dict) -> None:
    _charge(manifest, 0)
    if manifest["spent_credits"] + 1 > manifest["matrix_cap_credits"]:
        raise CreditCapError(
            "refusing a fetch that would pass the credit cap "
            f"at {manifest['spent_credits']} spent"
        )
    if manifest["spent_credits"] + 1 > manifest["budget_credits"]:
        raise CreditCapError(
            "refusing a fetch that would pass the budget "
            f"at {manifest['spent_credits']} spent"
        )


def _entry(manifest: dict, slot: Slot, role: str, root_url: str, page_limit: int, storage: str) -> dict:
    for entry in manifest["sites"]:
        if entry["domain"] == slot.domain and entry["site"] == slot.site and entry["role"] == role:
            return entry
    entry = {
        "domain": slot.domain,
        "site": slot.site,
        "split": slot.split,
        "role": role,
        "root_url": root_url,
        "page_limit": page_limit,
        "map_credits": 0,
        "scrape_credits": 0,
        "pages_kept": 0,
        "pages_dropped": {},
        "paths_skipped": 0,
        "http_status": {},
        "started_at": utc_now(),
        "finished_at": None,
        "resume_count": 0,
        "active": False,
        "storage": storage,
    }
    manifest["sites"].append(entry)
    return entry


def _refresh_counts(entry: dict, pages: list[SavedPage], skipped: int) -> None:
    dropped: Counter[str] = Counter()
    status: Counter[str] = Counter()
    kept = 0
    for page in pages:
        status[str(page.status_code)] += 1
        if page.kept:
            kept += 1
        elif page.drop_reason:
            dropped[page.drop_reason] += 1
    entry["pages_kept"] = kept
    entry["pages_dropped"] = dict(dropped)
    entry["http_status"] = dict(status)
    entry["paths_skipped"] = skipped
    entry["finished_at"] = utc_now()


def _load_links(directory: Path) -> list[str] | None:
    path = directory / "map_links.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["links"]


def _save_links(directory: Path, links: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "map_links.json").write_text(
        json.dumps({"links": links}, indent=2) + "\n",
        encoding="utf-8",
    )


def collect_role(
    *,
    manifest: dict,
    matrix: Matrix,
    slot: Slot,
    raw_root: Path,
    client: FirecrawlClient,
    role: str,
    root_url: str,
    page_limit: int,
) -> tuple[dict, list[SavedPage]]:
    backup = role == "backup"
    directory = storage_dir(raw_root, slot, backup=backup)
    storage = f"{slot.domain}/{slot.site}__backup" if backup else f"{slot.domain}/{slot.site}"
    existed = (directory / "pages.json").is_file() or (directory / "map_links.json").is_file()
    entry = _entry(manifest, slot, role, root_url, page_limit, storage)
    if existed:
        entry["resume_count"] = int(entry.get("resume_count") or 0) + 1
    pages = load_saved_pages(directory)
    saved = {page.url for page in pages}
    links = _load_links(directory)
    if links is None:
        _guard_one(manifest)
        try:
            links, attempts = client.map_url(root_url)
        except FirecrawlError as exc:
            _charge(manifest, exc.attempts)
            save_manifest(raw_root, manifest)
            raise
        _charge(manifest, attempts)
        entry["map_credits"] = int(entry["map_credits"]) + attempts
        links = [canonical_url(link) for link in links]
        _save_links(directory, links)
        save_manifest(raw_root, manifest)
    pending, skipped = select_urls(
        links,
        root_url,
        matrix.exclude_segments,
        slot.include_prefixes,
        slot.extra_exclude_segments,
        page_limit,
        saved,
    )
    for url in pending:
        _guard_one(manifest)
        try:
            scraped, attempts = client.scrape_url(url)
        except FirecrawlError as exc:
            _charge(manifest, exc.attempts)
            entry["scrape_credits"] = int(entry["scrape_credits"]) + exc.attempts
            save_manifest(raw_root, manifest)
            raise
        _charge(manifest, attempts)
        entry["scrape_credits"] = int(entry["scrape_credits"]) + attempts
        pages.append(
            judge_page(url, slot.domain, slot.site, scraped["status_code"], scraped["markdown"])
        )
        save_saved_pages(directory, pages)
        save_manifest(raw_root, manifest)
    pages = apply_site_clean(pages)
    save_saved_pages(directory, pages)
    _refresh_counts(entry, pages, skipped)
    save_manifest(raw_root, manifest)
    return entry, pages


def _kept(pages: list[SavedPage]) -> int:
    return sum(1 for page in pages if page.kept)


def collect_slot(
    *,
    manifest: dict,
    matrix: Matrix,
    slot: Slot,
    raw_root: Path,
    client: FirecrawlClient,
    page_limit: int,
) -> None:
    for entry in manifest["sites"]:
        if entry["domain"] == slot.domain and entry["site"] == slot.site:
            entry["active"] = False
    primary, primary_pages = collect_role(
        manifest=manifest,
        matrix=matrix,
        slot=slot,
        raw_root=raw_root,
        client=client,
        role="primary",
        root_url=slot.root_url,
        page_limit=page_limit,
    )
    if _kept(primary_pages) >= matrix.min_kept_pages:
        primary["active"] = True
        save_manifest(raw_root, manifest)
        return
    if not slot.backup_url:
        primary["active"] = False
        save_manifest(raw_root, manifest)
        raise SlotBlocked(
            f"{slot.site} kept {_kept(primary_pages)} pages and has no backup "
            f"(minimum {matrix.min_kept_pages})"
        )
    backup, backup_pages = collect_role(
        manifest=manifest,
        matrix=matrix,
        slot=slot,
        raw_root=raw_root,
        client=client,
        role="backup",
        root_url=slot.backup_url,
        page_limit=page_limit,
    )
    if _kept(backup_pages) >= matrix.min_kept_pages:
        primary["active"] = False
        backup["active"] = True
        save_manifest(raw_root, manifest)
        return
    backup["active"] = False
    save_manifest(raw_root, manifest)
    raise SlotBlocked(
        f"{slot.site} kept {_kept(primary_pages)} primary pages and "
        f"{_kept(backup_pages)} backup pages (minimum {matrix.min_kept_pages})"
    )


def collect_matrix(
    slots: tuple[Slot, ...],
    matrix: Matrix,
    raw_root: Path,
    client: FirecrawlClient,
    *,
    pilot: bool,
    page_limit: int | None = None,
) -> dict:
    manifest = load_manifest(raw_root, matrix)
    if pilot:
        manifest["pilot"] = {
            "sites": [slot.site for slot in slots],
            "output": "project/artifacts/pilot",
        }
        save_manifest(raw_root, manifest)
    for slot in slots:
        limit = page_limit if page_limit is not None else slot.page_limit
        collect_slot(
            manifest=manifest,
            matrix=matrix,
            slot=slot,
            raw_root=raw_root,
            client=client,
            page_limit=limit,
        )
    return manifest
