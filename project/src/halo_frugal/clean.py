"""Drop empty, non-English, and duplicate pages. Keep headings, code, tables, and flags."""

from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit

from halo_frugal.schema import SavedPage, content_hash, utc_now
from halo_frugal.sites import Matrix, Slot

FINALIZATION_VALIDATION_SITES = ("flyio", "lemon-squeezy", "ruff", "polars", "revenuecat", "turso")
FINALIZATION_TEST_SITES = ("adyen", "pydantic", "qdrant", "posthog", "convex")


def is_finalization_site(slot: Slot, matrix: Matrix) -> bool:
    return slot == matrix.slot_by_site(slot.site) and (
        (slot.split == "val" and slot.site in FINALIZATION_VALIDATION_SITES)
        or (slot.split == "test" and slot.site in FINALIZATION_TEST_SITES)
    )

SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".bmp",
    ".avif",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".7z",
    ".rar",
    ".pdf",
}
STOPWORDS = {"the", "and", "of", "to", "for", "is", "with", "this", "that", "from"}
FLAG_LINE = re.compile(r"(--[a-zA-Z][\w-]*|feature flag)", re.IGNORECASE)


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def exclusion_reason(
    url: str,
    root_url: str,
    exclude_segments: tuple[str, ...],
    include_prefixes: tuple[str, ...],
    extra_exclude_segments: tuple[str, ...],
) -> str | None:
    """Return excluded_path when a mapped URL must not be scraped."""
    here = urlsplit(canonical_url(url))
    root = urlsplit(canonical_url(root_url))
    if here.netloc != root.netloc:
        return "excluded_path"
    suffix = ""
    leaf = here.path.rsplit("/", 1)[-1]
    if "." in leaf:
        suffix = "." + leaf.rsplit(".", 1)[-1].lower()
    if suffix in SKIP_SUFFIXES:
        return "excluded_path"
    segments = {segment.lower() for segment in here.path.split("/") if segment}
    blocked = {segment.lower() for segment in exclude_segments + extra_exclude_segments}
    if segments & blocked:
        return "excluded_path"
    if include_prefixes and not any(here.path.startswith(prefix) for prefix in include_prefixes):
        return "excluded_path"
    return None


def select_urls(
    links: list[str],
    root_url: str,
    exclude_segments: tuple[str, ...],
    include_prefixes: tuple[str, ...],
    extra_exclude_segments: tuple[str, ...],
    page_limit: int,
    already_saved: set[str],
) -> tuple[list[str], int]:
    """Stable path order. Returns URLs still to scrape, and how many links were skipped."""
    skipped = 0
    chosen: list[str] = []
    seen: set[str] = set()
    for link in links:
        url = canonical_url(link)
        if url in seen:
            continue
        seen.add(url)
        if exclusion_reason(url, root_url, exclude_segments, include_prefixes, extra_exclude_segments):
            skipped += 1
            continue
        chosen.append(url)
    chosen.sort(key=lambda url: (urlsplit(url).path, url))
    pending = [url for url in chosen if url not in already_saved]
    room = max(0, page_limit - len(already_saved & set(chosen)))
    return pending[:room], skipped


def finalization_url_key(url: str) -> str:
    parts = urlsplit(canonical_url(url))
    path = parts.path.removesuffix(".md") or "/"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def finalization_links(links: list[str], slot: Slot, matrix: Matrix) -> list[str]:
    """Select in-scope documents; prefer the HTML URL when both representations are mapped."""
    root = urlsplit(slot.root_url).path.rstrip("/")
    chosen: dict[str, str] = {}
    for link in sorted({canonical_url(link) for link in links}):
        key = finalization_url_key(link)
        parts = urlsplit(key)
        if parts.scheme != "https" or not (parts.path == root or parts.path.startswith(root + "/")):
            continue
        if exclusion_reason(key, slot.root_url, matrix.exclude_segments, slot.include_prefixes,
                            slot.extra_exclude_segments):
            continue
        segments = set(parts.path.lower().strip("/").split("/"))
        if segments & {"_next", "404", "404.html", "500", "500.html", "not-found"}:
            continue
        if key not in chosen or link == key:
            chosen[key] = link
    return [chosen[key] for key in sorted(chosen)]


def finalization_pages(pages: list[SavedPage], slot: Slot, matrix: Matrix) -> list[SavedPage]:
    """Return unique usable documents for this slot, excluding alternate providers and HTTP errors."""
    by_url = {canonical_url(p.url): p for p in pages
              if p.kept and p.site == slot.site and p.domain == slot.domain and 200 <= p.status_code < 300}
    selected = finalization_links(list(by_url), slot, matrix)
    seen: set[str] = set()
    result: list[SavedPage] = []
    for url in selected:
        page = by_url[url]
        digest = content_hash(page.markdown)
        if page.markdown.strip() and digest not in seen:
            result.append(page)
            seen.add(digest)
    return result


def _is_english(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 40:
        return False
    latin = sum(1 for char in letters if ord(char) < 128)
    if latin / len(letters) < 0.8:
        return False
    words = re.findall(r"[A-Za-z']+", text.lower())
    return len(words) < 20 or sum(1 for word in words if word in STOPWORDS) >= 2


def _protected(lines: list[str]) -> set[int]:
    protected: set[int] = set()
    in_fence = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            protected.add(index)
            continue
        if in_fence or stripped.startswith("#") or stripped.startswith("|") or FLAG_LINE.search(line):
            protected.add(index)
    return protected


def strip_repeated_lines(texts: list[str]) -> list[str]:
    """Remove short lines that repeat across the site, except structure and flags."""
    parsed = [text.splitlines() for text in texts]
    counts: Counter[str] = Counter()
    for lines in parsed:
        protected = _protected(lines)
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or index in protected or len(stripped) > 120:
                continue
            counts[stripped] += 1
    if len(texts) < 2:
        return texts
    threshold = len(texts) if len(texts) < 3 else max(3, (len(texts) + 1) // 2)
    cleaned: list[str] = []
    for lines in parsed:
        protected = _protected(lines)
        kept = []
        for index, line in enumerate(lines):
            stripped = line.strip()
            if index not in protected and stripped and counts[stripped] >= threshold and len(stripped) <= 120:
                continue
            kept.append(line)
        cleaned.append("\n".join(kept).strip() + ("\n" if kept else ""))
    return cleaned


def judge_page(url: str, domain: str, site: str, status_code: int, markdown: str) -> SavedPage:
    reason = None
    text = markdown.strip()
    letters = sum(1 for char in text if char.isalpha())
    if status_code == 403:
        reason = "forbidden"
    elif status_code == 404:
        reason = "missing"
    elif not text or letters < 40:
        reason = "empty"
    elif not _is_english(text):
        reason = "non_english"
    kept = reason is None
    return SavedPage(
        url=url,
        domain=domain,
        site=site,
        status_code=status_code,
        markdown=text if kept else "",
        kept=kept,
        drop_reason=reason,
        content_hash=content_hash(text) if kept else None,
        fetched_at=utc_now(),
    )


def mark_duplicates(pages: list[SavedPage]) -> list[SavedPage]:
    """Keep the first saved copy for a repeated canonical URL or identical text."""
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    result: list[SavedPage] = []
    for page in pages:
        if not page.kept:
            result.append(page)
            continue
        if page.url in seen_urls:
            result.append(_drop(page, "duplicate_url"))
            continue
        if page.content_hash in seen_hashes:
            result.append(_drop(page, "duplicate_text"))
            continue
        seen_urls.add(page.url)
        if page.content_hash:
            seen_hashes.add(page.content_hash)
        result.append(page)
    return result


def _drop(page: SavedPage, reason: str) -> SavedPage:
    return SavedPage(
        url=page.url,
        domain=page.domain,
        site=page.site,
        status_code=page.status_code,
        markdown="",
        kept=False,
        drop_reason=reason,
        content_hash=None,
        fetched_at=page.fetched_at,
    )


def apply_site_clean(pages: list[SavedPage]) -> list[SavedPage]:
    """Strip repeated chrome, then drop duplicates. Structural lines stay."""
    kept_indexes = [index for index, page in enumerate(pages) if page.kept]
    texts = strip_repeated_lines([pages[index].markdown for index in kept_indexes])
    updated = list(pages)
    for index, text in zip(kept_indexes, texts, strict=True):
        page = pages[index]
        if not text.strip():
            updated[index] = _drop(page, "empty")
            continue
        updated[index] = SavedPage(
            url=page.url,
            domain=page.domain,
            site=page.site,
            status_code=page.status_code,
            markdown=text.strip() + "\n",
            kept=True,
            drop_reason=None,
            content_hash=content_hash(text.strip() + "\n"),
            fetched_at=page.fetched_at,
        )
    return mark_duplicates(updated)
