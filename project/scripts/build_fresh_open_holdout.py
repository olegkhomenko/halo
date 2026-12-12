"""Crawl, generate (with Mistral Large), and freeze a 100% open-licensed fresh holdout benchmark.

Zero overlap with train_scaled.jsonl, train.jsonl, val.jsonl, test.jsonl, or model_gate.
Zero Kimi authorship: tests both cross-domain AND cross-generator generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.clean import (  # noqa: E402
    canonical_url,
    finalization_links,
    finalization_pages,
    finalization_url_key,
    judge_page,
)
from halo_frugal.collect import load_saved_pages, save_saved_pages  # noqa: E402
from halo_frugal.envfile import WriterSettings, load_dotenv  # noqa: E402
from halo_frugal.finalize import BASE_MODEL, QuestionSet  # noqa: E402
from halo_frugal.firecrawl_client import FirecrawlClient, FirecrawlError  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    FINALIZATION_PASSAGE_CHARS,
    FINALIZATION_PROMPT_VERSION,
    TARGETS,
    ChatCompletionsClient,
    _accept_finalization_rows,
    _cached_writer_content,
    _messages,
    read_jsonl,
    write_jsonl,
)
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.schema import SavedPage, content_hash  # noqa: E402
from halo_frugal.sites import Matrix, Slot, load_matrix  # noqa: E402

CONFIG_PATH = ROOT / "project" / "sites_fresh_holdout.json"
RAW_FRESH = ROOT / "project" / "raw_crawl_fresh"
OUT_DIR = ROOT / "project" / "artifacts" / "fresh_holdout"
DEFAULT_RELEASE = Path(os.environ.get("HALO_FRUGAL_RELEASE_DIR", str(ROOT / "project" / "artifacts" / "frozen-release")))
SCALED_TRAIN = ROOT / "project" / "artifacts" / "scaled" / "train_scaled.jsonl"
MAX_CREDITS = 400


def _load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _slot_from_entry(entry: dict[str, Any]) -> Slot:
    return Slot(
        domain=entry["domain"],
        site=entry["site"],
        split="val",
        root_url=entry["root_url"],
        backup_url=None,
        page_limit=int(entry["page_limit"]),
        include_prefixes=tuple(entry.get("include_prefixes") or ()),
        extra_exclude_segments=tuple(entry.get("extra_exclude_segments") or ()),
    )


def _fake_matrix(cfg: dict[str, Any], slots: list[Slot]) -> Matrix:
    return replace(
        load_matrix(),
        exclude_segments=tuple(cfg["exclude_segments"]),
        matrix_cap_credits=MAX_CREDITS,
        budget_credits=MAX_CREDITS,
        min_kept_pages=15,
        pilot_quotas=dict(cfg["target_quotas"]),
        slots=tuple(slots),
    )


def _reject_overlap(entries: list[dict[str, Any]]) -> None:
    matrix = load_matrix()
    scaled_cfg = json.loads((ROOT / "project" / "sites_scaled_train.json").read_text(encoding="utf-8"))
    forbidden = {slot.site for slot in matrix.slots} | {e["site"] for e in scaled_cfg["sites"]}
    bad = sorted({e["site"] for e in entries} & forbidden)
    if bad:
        raise ValueError(f"fresh holdout sites overlap existing train/val/test sites: {bad}")


def _site_dir(entry: dict[str, Any]) -> Path:
    return RAW_FRESH / entry["domain"] / entry["site"]


def _crawl_one(entry: dict[str, Any], slot: Slot, matrix: Matrix, client: FirecrawlClient, lock: threading.Lock, state: dict[str, int]) -> dict[str, Any]:
    sdir = _site_dir(entry)
    sdir.mkdir(parents=True, exist_ok=True)
    existing = load_saved_pages(sdir) if (sdir / "pages.json").is_file() else []
    eligible = finalization_pages(existing, slot, matrix)
    target = int(entry["page_limit"])
    if len(eligible) >= target:
        print(f"[fresh-crawl] SKIP {slot.site}: already {len(eligible)}/{target} pages", flush=True)
        return {"site": slot.site, "eligible_pages": len(eligible), "credits_spent": 0}

    links_path = sdir / "map_links.json"
    credits_local = 0
    if links_path.is_file():
        mapped = json.loads(links_path.read_text(encoding="utf-8"))["links"]
    else:
        links, attempts = client.map_url(slot.root_url)
        with lock:
            state["spent"] += attempts
        credits_local += attempts
        mapped = [canonical_url(link) for link in links]
        links_path.write_text(json.dumps({"links": mapped}, indent=2) + "\n", encoding="utf-8")

    candidates = finalization_links(mapped, slot, matrix)
    seen_keys = {finalization_url_key(p.url) for p in existing}
    to_fetch = [url for url in candidates if finalization_url_key(url) not in seen_keys]
    pages = list(existing)
    errors = 0
    newly = 0

    for url in to_fetch:
        if len(finalization_pages(pages, slot, matrix)) >= target:
            break
        with lock:
            if state["spent"] >= MAX_CREDITS:
                break
        try:
            scraped, attempts = client.scrape_url(url)
            with lock:
                state["spent"] += attempts
            credits_local += attempts
            pages.append(judge_page(url, slot.domain, slot.site, scraped["status_code"], scraped["markdown"]))
            newly += 1
            if newly % 5 == 0:
                save_saved_pages(sdir, pages)
        except FirecrawlError as exc:
            errors += 1
            print(f"[fresh-crawl] WARN {slot.site} {url}: {exc}", file=sys.stderr, flush=True)
            if errors >= 6:
                break

    save_saved_pages(sdir, pages)
    final_eligible = finalization_pages(pages, slot, matrix)
    print(f"[fresh-crawl] DONE {slot.site}: eligible={len(final_eligible)}/{target} (credits={credits_local})", flush=True)
    return {"site": slot.site, "eligible_pages": len(final_eligible), "credits_spent": credits_local}


def _mistral_client(model_id: str) -> ChatCompletionsClient:
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set in .env")
    return ChatCompletionsClient(
        WriterSettings(
            base_url="https://api.mistral.ai/v1/",
            api_key=key,
            model=model_id,
        )
    )


def _normalize_mistral_content(content: str, offered: dict[str, str]) -> str:
    """Resolve Mistral JSON fences, string quotes, and missing/duplicate gold_urls."""
    import re  # noqa: PLC0415

    raw = content.strip()
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", raw, flags=re.S)
    if m:
        raw = m.group(1).strip()
    else:
        first_obj = raw.find("{")
        first_arr = raw.find("[")
        starts = [i for i in (first_obj, first_arr) if i >= 0]
        if starts:
            raw = raw[min(starts) :].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return content
    records = parsed.get("records") if isinstance(parsed, dict) else parsed
    if not isinstance(records, list):
        return content
    changed = raw != content.strip()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        quotes = rec.get("gold_quotes")
        if isinstance(quotes, list) and quotes:
            fixed_quotes = []
            for q in quotes:
                if isinstance(q, dict):
                    if not q.get("url") and isinstance(q.get("quote"), str):
                        matched_url = next((u for u, md in offered.items() if q["quote"] in md), None)
                        if matched_url is not None:
                            q = {**q, "url": matched_url}
                            changed = True
                    fixed_quotes.append(q)
                elif isinstance(q, str):
                    matched_url = next((u for u, md in offered.items() if q in md), None)
                    if matched_url is not None:
                        fixed_quotes.append({"url": matched_url, "quote": q})
                    changed = True
            rec["gold_quotes"] = fixed_quotes
            derived_urls = list(
                dict.fromkeys(item["url"] for item in fixed_quotes if isinstance(item, dict) and item.get("url"))
            )
            if derived_urls and (not rec.get("gold_urls") or len(rec.get("gold_urls", [])) != len(set(rec.get("gold_urls", [])))):
                rec["gold_urls"] = derived_urls
                changed = True
        elif isinstance(rec.get("gold_urls"), list):
            dedup = list(dict.fromkeys(u for u in rec["gold_urls"] if isinstance(u, str) and u.strip()))
            if dedup != rec["gold_urls"]:
                rec["gold_urls"] = dedup
                changed = True
    return json.dumps(parsed, ensure_ascii=False) if changed else raw


def _generate_one(entry: dict[str, Any], slot: Slot, matrix: Matrix, cfg: dict[str, Any], client: ChatCompletionsClient, seed: int) -> dict[str, Any]:
    saved = load_saved_pages(_site_dir(entry))
    pages = finalization_pages(saved, slot, matrix)
    corpus = {p.url: p.markdown for p in pages}
    counts = {name: Counter(dict.fromkeys(TARGETS, 0)) for name in ("discovered", "verified", "duplicates", "accepted")}
    failures: Counter = Counter()
    rows: dict[str, dict] = {}
    cache = OUT_DIR / "writer_cache"
    cache.mkdir(parents=True, exist_ok=True)
    cand_dir = OUT_DIR / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    target_quotas = dict(cfg["target_quotas"])
    batch_pages = int(cfg["batch_pages"])
    batch_cap = dict(cfg["batch_cap"])
    usable = [p for p in pages if len(p.markdown.strip()) >= 200]
    ordered = sorted(usable, key=lambda p: content_hash(f"fresh-mistral-{seed}\n{p.url}"))

    batches = [ordered[i : i + batch_pages] for i in range(0, len(ordered), batch_pages) if len(ordered[i : i + batch_pages]) >= 2]
    if len(ordered) >= batch_pages + 3:
        batches.extend(ordered[i : i + batch_pages] for i in range(3, len(ordered), batch_pages) if len(ordered[i : i + batch_pages]) >= 2)

    calls = 0
    for idx, chunk in enumerate(batches):
        missing = {k: min(batch_cap[k], target_quotas[k] - counts["accepted"][k]) for k in target_quotas if counts["accepted"][k] < target_quotas[k]}
        if not missing:
            break
        batch = [replace(p, markdown=p.markdown[:FINALIZATION_PASSAGE_CHARS]) for p in chunk]
        messages = _messages(slot, batch, seed + idx, missing)
        key = content_hash(json.dumps([FINALIZATION_PROMPT_VERSION, client.settings.base_url, client.settings.model, messages], ensure_ascii=False))
        cached = cache / f"{key}.json"
        if cached.is_file():
            content = _cached_writer_content(cached)
        else:
            try:
                content = client.complete(messages)
            except Exception as exc:
                failures[f"writer_error:{type(exc).__name__}"] += 1
                print(f"[fresh-gen] WARN {slot.site} batch {idx}: {exc}", file=sys.stderr, flush=True)
                continue
            cached.write_text(json.dumps({"content": content}, ensure_ascii=False) + "\n", encoding="utf-8")
            calls += 1
        offered = {p.url: p.markdown for p in batch}
        normalized = _normalize_mistral_content(content, offered)
        _accept_finalization_rows(normalized, slot, corpus, offered, rows, counts, failures)

    write_jsonl(cand_dir / f"{slot.site}.jsonl", list(rows.values()))
    summary = {
        "site": slot.site,
        "eligible_pages": len(pages),
        "accepted_total": len(rows),
        "accepted": dict(counts["accepted"]),
        "target": target_quotas,
        "api_calls": calls,
        "top_failures": failures.most_common(3),
    }
    print(f"[fresh-gen] {slot.site:12s} pages={len(pages):2d} accepted={len(rows):2d} {dict(counts['accepted'])} (calls={calls})", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")
    cfg = _load_config()
    entries = list(cfg["sites"])
    _reject_overlap(entries)
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)

    # 1. Crawl all 4 open-licensed sites in parallel
    fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not fc_key:
        raise RuntimeError("FIRECRAWL_API_KEY is not set")
    fc_client = FirecrawlClient(fc_key)
    lock = threading.Lock()
    state = {"spent": 0}
    crawl_res = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_crawl_one, e, s, matrix, fc_client, lock, state) for e, s in zip(entries, slots, strict=True)]
        for f in as_completed(futs):
            crawl_res.append(f.result())

    # 2. Generate verified rows with Mistral Large (ZERO Kimi)
    m_client = _mistral_client(cfg["writer_model"])
    gen_res = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_generate_one, e, s, matrix, cfg, m_client, args.seed) for e, s in zip(entries, slots, strict=True)]
        for f in as_completed(futs):
            gen_res.append(f.result())

    # 3. Deduplicate against ALL existing train/val/test/gate splits and freeze manifest.json
    protected_rows: list[dict] = []
    for p in (
        DEFAULT_RELEASE / "train.jsonl",
        DEFAULT_RELEASE / "val.jsonl",
        DEFAULT_RELEASE / "test.jsonl",
        ROOT / "project/artifacts/model_gate/sample.jsonl",
        SCALED_TRAIN,
    ):
        if p.is_file():
            protected_rows.extend(read_jsonl(p))
    protected = QuestionSet(protected_rows)
    seen = QuestionSet([])

    all_docs: list[dict] = []
    seen_urls: set[str] = set()
    kept_rows: list[dict] = []
    overlaps = 0
    for e, s in zip(entries, slots, strict=True):
        pages = finalization_pages(load_saved_pages(_site_dir(e)), s, matrix)
        for p in pages:
            if p.url not in seen_urls:
                seen_urls.add(p.url)
                all_docs.append({"url": p.url, "markdown": p.markdown})
        cand_path = OUT_DIR / "candidates" / f"{s.site}.jsonl"
        for row in read_jsonl(cand_path):
            if protected.overlap(row) or seen.overlap(row):
                overlaps += 1
                continue
            seen.add(row)
            row["split"] = "val"
            kept_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_path = OUT_DIR / "val.jsonl"
    write_jsonl(val_path, kept_rows)
    idx_dir = OUT_DIR / "index" / "val"
    build_index(all_docs, idx_dir)

    files = {}
    for rel in ("val.jsonl", "index/val/documents.json", "index/val/bm25.json", "index/val/hybrid.json"):
        files[rel] = hashlib.sha256((OUT_DIR / rel).read_bytes()).hexdigest()

    manifest = {
        "profile": "finalization",
        "purpose": cfg["purpose"],
        "writer_provider": cfg["writer_provider"],
        "writer_model": cfg["writer_model"],
        "base_model": BASE_MODEL,
        "overlaps_dropped": overlaps,
        "indexed_pages": len(all_docs),
        "splits": {"val": {"rows": len(kept_rows), "by_type": dict(Counter(r["question_type"] for r in kept_rows)), "by_site": dict(Counter(r["site"] for r in kept_rows))}},
        "files": files,
        "crawl_summary": sorted(crawl_res, key=lambda r: r["site"]),
        "generate_summary": sorted(gen_res, key=lambda r: r["site"]),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(kept_rows), "overlaps": overlaps, "pages": len(all_docs), "by_type": manifest["splits"]["val"]["by_type"], "by_site": manifest["splits"]["val"]["by_site"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
