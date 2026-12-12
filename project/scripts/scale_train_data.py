"""Scale open-licensed training corpora, verified questions, and evidence SFT traces (Tier-2).

Leaves project/sites.json and the sealed 160-row train.jsonl untouched.
Stages crawled pages under project/raw_crawl_scaled/ and generated questions,
indices, and SFT traces under project/artifacts/scaled/.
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
sys.path.insert(0, str(ROOT / "project" / "scripts"))

from halo_frugal.clean import (  # noqa: E402
    canonical_url,
    finalization_links,
    finalization_pages,
    finalization_url_key,
    judge_page,
)
from halo_frugal.collect import load_saved_pages, save_saved_pages  # noqa: E402
from halo_frugal.envfile import load_dotenv, resolve_writer_settings  # noqa: E402
from halo_frugal.finalize import QuestionSet  # noqa: E402
from halo_frugal.firecrawl_client import FirecrawlClient, FirecrawlError  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    FINALIZATION_PASSAGE_CHARS,
    FINALIZATION_PROMPT_VERSION,
    TARGETS,
    ChatCompletionsClient,
    _accept_finalization_rows,
    _cached_writer_content,
    _messages,
    pages_for_writer,
    read_jsonl,
    write_jsonl,
)
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.schema import SavedPage, content_hash  # noqa: E402
from halo_frugal.sites import Matrix, Slot, load_matrix, storage_dir  # noqa: E402
from prepare_evidence_sft import UnreachableEvidence, build_trace  # noqa: E402

CONFIG_PATH = ROOT / "project" / "sites_scaled_train.json"
RAW_EXISTING = ROOT / "project" / "raw_crawl"
RAW_SCALED = ROOT / "project" / "raw_crawl_scaled"
ARTIFACTS_SCALED = ROOT / "project" / "artifacts" / "scaled"
DEFAULT_RELEASE = Path(os.environ.get("HALO_FRUGAL_RELEASE_DIR", str(ROOT / "project" / "artifacts" / "frozen-release")))
MAX_CREDITS = 3500


def _load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _slot_from_entry(entry: dict[str, Any]) -> Slot:
    return Slot(
        domain=entry["domain"],
        site=entry["site"],
        split="train",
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
        min_kept_pages=20,
        pilot_quotas=dict(cfg["target_quotas"]),
        slots=tuple(slots),
    )


def _reject_eval_overlap(entries: list[dict[str, Any]]) -> None:
    """Refuse any scaled training site that overlaps val, test, or gate sites in sites.json."""
    matrix = load_matrix()
    forbidden = {slot.site for slot in matrix.slots if slot.split != "train"} | {"httpx", "click", "kubernetes"}
    bad = sorted({entry["site"] for entry in entries} & forbidden)
    if bad:
        raise ValueError(f"scaled train sites overlap held-out splits: {bad}")


def _site_dir(entry: dict[str, Any]) -> Path:
    return RAW_SCALED / entry["domain"] / entry["site"]


def _seed_existing_pages(entry: dict[str, Any], slot: Slot) -> list[SavedPage]:
    dest = _site_dir(entry)
    existing = load_saved_pages(dest)
    if existing:
        return existing
    if entry.get("seed_from_raw"):
        src = storage_dir(RAW_EXISTING, slot, backup=False)
        pages = load_saved_pages(src)
        if pages:
            save_saved_pages(dest, pages)
            return pages
    return []


def _crawl_one_site(
    entry: dict[str, Any],
    slot: Slot,
    matrix: Matrix,
    client: FirecrawlClient,
    credit_lock: threading.Lock,
    credit_state: dict[str, int],
) -> dict[str, Any]:
    dest = _site_dir(entry)
    dest.mkdir(parents=True, exist_ok=True)
    pages = _seed_existing_pages(entry, slot)
    links_path = dest / "map_links.json"
    if links_path.is_file():
        links = json.loads(links_path.read_text(encoding="utf-8"))["links"]
    else:
        with credit_lock:
            if credit_state["spent"] + 1 > credit_state["limit"]:
                raise RuntimeError("credit limit reached before map")
        links, attempts = client.map_url(slot.root_url)
        with credit_lock:
            credit_state["spent"] += attempts
        links = [canonical_url(link) for link in links]
        links_path.write_text(json.dumps({"links": links}, indent=2) + "\n", encoding="utf-8")

    chosen = finalization_links(links, slot, matrix)
    visited = {finalization_url_key(p.url) for p in pages}
    pending = [url for url in chosen if finalization_url_key(url) not in visited]
    kept_before = len(finalization_pages(pages, slot, matrix))
    newly_scraped = 0
    errors = 0
    for url in pending:
        if len(finalization_pages(pages, slot, matrix)) >= slot.page_limit:
            break
        with credit_lock:
            if credit_state["spent"] + 1 > credit_state["limit"]:
                break
        try:
            scraped, attempts = client.scrape_url(url)
            with credit_lock:
                credit_state["spent"] += attempts
            pages.append(judge_page(url, slot.domain, slot.site, scraped["status_code"], scraped["markdown"]))
            newly_scraped += 1
            if newly_scraped % 5 == 0:
                save_saved_pages(dest, pages)
        except FirecrawlError:
            errors += 1
            if errors >= 6:
                break
    save_saved_pages(dest, pages)
    eligible = len(finalization_pages(pages, slot, matrix))
    summary = {
        "site": slot.site,
        "mapped_in_scope": len(chosen),
        "saved_total": len(pages),
        "eligible_before": kept_before,
        "eligible_after": eligible,
        "newly_scraped": newly_scraped,
        "errors": errors,
    }
    print(f"[crawl] {slot.site:20s} eligible {kept_before:2d} -> {eligible:2d}/{slot.page_limit} (+{newly_scraped}, err={errors})", flush=True)
    return summary


def cmd_crawl(cfg: dict[str, Any], sites_filter: set[str] | None, workers: int, credit_limit: int) -> int:
    load_dotenv(ROOT / ".env")
    entries = [e for e in cfg["sites"] if not sites_filter or e["site"] in sites_filter]
    _reject_eval_overlap(entries)
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY is required for crawl")
    client = FirecrawlClient(api_key=api_key)
    credit_lock = threading.Lock()
    credit_state = {"spent": 0, "limit": credit_limit}
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_crawl_one_site, entry, slot, matrix, client, credit_lock, credit_state): entry["site"]
            for entry, slot in zip(entries, slots, strict=True)
        }
        for future in as_completed(futures):
            site = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                print(f"[crawl] ERROR {site}: {exc}", file=sys.stderr, flush=True)
                results.append({"site": site, "error": str(exc)})
    RAW_SCALED.mkdir(parents=True, exist_ok=True)
    summary = {"spent_credits_this_run": credit_state["spent"], "sites": sorted(results, key=lambda r: r["site"])}
    (RAW_SCALED / "crawl_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[crawl] DONE. Credits spent this run: {credit_state['spent']}", flush=True)
    return 0


def _generate_one_site(
    entry: dict[str, Any],
    slot: Slot,
    matrix: Matrix,
    cfg: dict[str, Any],
    client: ChatCompletionsClient,
    seed: int,
) -> dict[str, Any]:
    saved = load_saved_pages(_site_dir(entry))
    pages = finalization_pages(saved, slot, matrix)
    corpus = {page.url: page.markdown for page in pages}
    counts = {name: Counter(dict.fromkeys(TARGETS, 0)) for name in ("discovered", "verified", "duplicates", "accepted")}
    failures: Counter = Counter()
    rows: dict[str, dict] = {}
    cache = ARTIFACTS_SCALED / "writer_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out_dir = ARTIFACTS_SCALED / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_quotas = dict(cfg["target_quotas"])
    batch_pages = int(cfg["batch_pages"])
    batch_cap = dict(cfg["batch_cap"])
    usable = [p for p in pages if len(p.markdown.strip()) >= 200]
    ordered = sorted(usable, key=lambda p: content_hash(f"scaled-{seed}\n{p.url}"))

    # Two passes with rotated offsets if pass 1 hasn't filled every target quota.
    batches: list[list[SavedPage]] = []
    for start in range(0, len(ordered), batch_pages):
        chunk = ordered[start : start + batch_pages]
        if len(chunk) >= 2:
            batches.append(chunk)
    if len(ordered) >= batch_pages + 3:
        for start in range(3, len(ordered), batch_pages):
            chunk = ordered[start : start + batch_pages]
            if len(chunk) >= 2:
                batches.append(chunk)

    calls_made = 0
    for batch_idx, chunk in enumerate(batches):
        missing = {
            kind: min(batch_cap[kind], target_quotas[kind] - counts["accepted"][kind])
            for kind in target_quotas
            if counts["accepted"][kind] < target_quotas[kind]
        }
        if not missing:
            break
        batch = [replace(page, markdown=page.markdown[:FINALIZATION_PASSAGE_CHARS]) for page in chunk]
        messages = _messages(slot, batch, seed + batch_idx, missing)
        key = content_hash(
            json.dumps([FINALIZATION_PROMPT_VERSION, client.settings.base_url, client.settings.model, messages], ensure_ascii=False)
        )
        cached = cache / f"{key}.json"
        if cached.is_file():
            content = _cached_writer_content(cached)
        else:
            try:
                content = client.complete(messages)
            except Exception as exc:
                failures[f"writer_error:{type(exc).__name__}"] += 1
                continue
            cached.write_text(json.dumps({"content": content}, ensure_ascii=False) + "\n", encoding="utf-8")
            calls_made += 1
        offered = {page.url: page.markdown for page in batch}
        _accept_finalization_rows(content, slot, corpus, offered, rows, counts, failures)

    write_jsonl(out_dir / f"{slot.site}.jsonl", list(rows.values()))
    summary = {
        "site": slot.site,
        "eligible_pages": len(pages),
        "accepted_total": len(rows),
        "accepted": dict(counts["accepted"]),
        "target": target_quotas,
        "calls_made": calls_made,
        "top_failures": failures.most_common(3),
    }
    print(f"[generate] {slot.site:20s} pages={len(pages):2d} accepted={len(rows):3d} {dict(counts['accepted'])} (api_calls={calls_made})", flush=True)
    return summary


def cmd_generate(cfg: dict[str, Any], sites_filter: set[str] | None, workers: int, seed: int) -> int:
    load_dotenv(ROOT / ".env")
    entries = [e for e in cfg["sites"] if not sites_filter or e["site"] in sites_filter]
    _reject_eval_overlap(entries)
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)
    settings = resolve_writer_settings()
    client = ChatCompletionsClient(settings)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_generate_one_site, entry, slot, matrix, cfg, client, seed): entry["site"]
            for entry, slot in zip(entries, slots, strict=True)
        }
        for future in as_completed(futures):
            site = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                print(f"[generate] ERROR {site}: {exc}", file=sys.stderr, flush=True)
                results.append({"site": site, "error": str(exc)})
    ARTIFACTS_SCALED.mkdir(parents=True, exist_ok=True)
    total_rows = sum(r.get("accepted_total", 0) for r in results)
    summary = {"total_candidate_rows": total_rows, "sites": sorted(results, key=lambda r: r["site"])}
    (ARTIFACTS_SCALED / "generate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[generate] DONE. Total verified candidate rows: {total_rows}", flush=True)
    return 0


def cmd_build(
    cfg: dict[str, Any],
    release_dir: Path,
    include_frozen_train: bool,
    *,
    verbatim_evidence: bool = False,
    pivot_recovery: bool = False,
    keyword_reformulation: bool = False,
    extra_rows_paths: list[Path] | None = None,
    replay_jsonl: Path | None = None,
    rows_output_name: str = "train_scaled.jsonl",
    output_name: str = "evidence_sft_v3.jsonl",
) -> int:
    """Deduplicate against val/test/gate, build scaled BM25+hybrid index, and replay evidence SFT traces."""
    entries = list(cfg["sites"])
    _reject_eval_overlap(entries)
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)

    # Load ALL held-out splits to guarantee zero exact or near-duplicate overlap.
    protected_rows: list[dict[str, Any]] = []
    for name in ("val.jsonl", "test.jsonl"):
        p = release_dir / name
        if p.is_file():
            protected_rows.extend(read_jsonl(p))
    gate_path = ROOT / "project/artifacts/model_gate/sample.jsonl"
    if gate_path.is_file():
        protected_rows.extend(read_jsonl(gate_path))
    fresh_holdout_path = ROOT / "project/artifacts/fresh_holdout/val.jsonl"
    if fresh_holdout_path.is_file():
        protected_rows.extend(read_jsonl(fresh_holdout_path))
    if not protected_rows:
        raise RuntimeError(f"no held-out splits found under {release_dir}; refusing unguarded build")
    protected = QuestionSet(protected_rows)
    seen = QuestionSet([])

    all_docs: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    overlaps = 0

    for entry, slot in zip(entries, slots, strict=True):
        pages = finalization_pages(load_saved_pages(_site_dir(entry)), slot, matrix)
        cand_path = ARTIFACTS_SCALED / "candidates" / f"{slot.site}.jsonl"
        if not cand_path.is_file() or not pages:
            continue
        for page in pages:
            if page.url not in seen_urls:
                seen_urls.add(page.url)
                all_docs.append({"url": page.url, "markdown": page.markdown, "fetched_at": page.fetched_at, "site": slot.site})
        for row in read_jsonl(cand_path):
            if protected.overlap(row) or seen.overlap(row):
                overlaps += 1
                continue
            seen.add(row)
            kept_rows.append(row)

    if include_frozen_train:
        frozen_train = release_dir / "train.jsonl"
        frozen_docs = release_dir / "index/train/documents.json"
        if frozen_train.is_file() and frozen_docs.is_file():
            for doc in json.loads(frozen_docs.read_text(encoding="utf-8")):
                if doc["url"] not in seen_urls:
                    seen_urls.add(doc["url"])
                    all_docs.append(doc)
            for row in read_jsonl(frozen_train):
                if protected.overlap(row) or seen.overlap(row):
                    overlaps += 1
                    continue
                seen.add(row)
                kept_rows.append(row)

    for extra_path in extra_rows_paths or []:
        if extra_path.is_file():
            for row in read_jsonl(extra_path):
                if protected.overlap(row) or seen.overlap(row):
                    overlaps += 1
                    continue
                seen.add(row)
                kept_rows.append(row)

    ARTIFACTS_SCALED.mkdir(parents=True, exist_ok=True)
    rows_path = ARTIFACTS_SCALED / rows_output_name
    write_jsonl(rows_path, kept_rows)
    index_dir = ARTIFACTS_SCALED / "index/train"
    build_index(all_docs, index_dir)
    print(f"[build] Deduplicated rows: {len(kept_rows)} (dropped {overlaps} overlaps), indexed pages: {len(all_docs)}", flush=True)

    included: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    traces = []
    for i, row in enumerate(kept_rows, 1):
        try:
            traces.append(
                build_trace(
                    row,
                    index_dir,
                    verbatim_evidence=verbatim_evidence,
                    pivot_recovery=pivot_recovery,
                    keyword_reformulation=keyword_reformulation,
                )
            )
        except (UnreachableEvidence, ValueError) as exc:
            excluded[str(exc)] += 1
        else:
            included[row["question_type"]] += 1
        if i % 200 == 0:
            print(f"[build] Replayed {i}/{len(kept_rows)} -> {len(traces)} traces", flush=True)

    replay_count = 0
    if replay_jsonl is not None and replay_jsonl.is_file():
        replay_rows = read_jsonl(replay_jsonl)
        traces.extend(replay_rows)
        replay_count = len(replay_rows)
        print(f"[build] Appended {replay_count} general-reasoning replay rows from {replay_jsonl}", flush=True)

    traces_path = ARTIFACTS_SCALED / output_name
    payload = "".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in traces).encode("utf-8")
    traces_path.write_bytes(payload)
    summary = {
        "output": output_name,
        "rows_output": rows_output_name,
        "verbatim_evidence": verbatim_evidence,
        "pivot_recovery": pivot_recovery,
        "keyword_reformulation": keyword_reformulation,
        "rows_total": len(kept_rows),
        "overlaps_dropped": overlaps,
        "indexed_pages": len(all_docs),
        "doc_conversations": len(traces) - replay_count,
        "replay_conversations": replay_count,
        "conversations": len(traces),
        "included": dict(included),
        "excluded": dict(excluded),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sites": dict(Counter(r["site"] for r in kept_rows)),
    }
    summary_name = f"build_summary_{Path(output_name).stem}.json" if output_name != "evidence_sft_v3.jsonl" else "build_summary.json"
    (ARTIFACTS_SCALED / summary_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_crawl = sub.add_parser("crawl")
    p_crawl.add_argument("--sites", default="", help="comma-separated subset of sites")
    p_crawl.add_argument("--workers", type=int, default=6)
    p_crawl.add_argument("--credit-limit", type=int, default=MAX_CREDITS)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--sites", default="", help="comma-separated subset of sites")
    p_gen.add_argument("--workers", type=int, default=6)
    p_gen.add_argument("--seed", type=int, default=0)

    p_build = sub.add_parser("build")
    p_build.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE)
    p_build.add_argument("--include-frozen-train", action="store_true")
    p_build.add_argument("--verbatim-evidence", action="store_true")
    p_build.add_argument("--pivot-recovery", action="store_true")
    p_build.add_argument("--keyword-reformulation", action="store_true")
    p_build.add_argument("--extra-rows", type=Path, action="append", default=[])
    p_build.add_argument("--replay-jsonl", type=Path, default=None)
    p_build.add_argument("--rows-output-name", default="train_scaled.jsonl")
    p_build.add_argument("--output-name", default="evidence_sft_v3.jsonl")

    args = parser.parse_args(argv)
    cfg = _load_config()
    if args.cmd == "crawl":
        filt = {s.strip() for s in args.sites.split(",") if s.strip()} or None
        return cmd_crawl(cfg, filt, args.workers, args.credit_limit)
    if args.cmd == "generate":
        filt = {s.strip() for s in args.sites.split(",") if s.strip()} or None
        return cmd_generate(cfg, filt, args.workers, args.seed)
    return cmd_build(
        cfg,
        args.release_dir,
        args.include_frozen_train,
        verbatim_evidence=args.verbatim_evidence,
        pivot_recovery=args.pivot_recovery,
        keyword_reformulation=args.keyword_reformulation,
        extra_rows_paths=args.extra_rows,
        replay_jsonl=args.replay_jsonl,
        rows_output_name=args.rows_output_name,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    raise SystemExit(main())
