"""Synthesize additional open-licensed training Q&As using Mistral Large on the 18 Tier-2 sites.

Uses already-crawled pages in project/raw_crawl_scaled/ (zero Firecrawl credits) to add
cross-generator training diversity (Kimi + Mistral), rebalance django, and expand hard
multi-hop and troubleshooting coverage with strict zero-overlap verification.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))
sys.path.insert(0, str(ROOT / "project" / "scripts"))

from build_fresh_open_holdout import _mistral_client, _normalize_mistral_content  # noqa: E402
from halo_frugal.clean import finalization_pages  # noqa: E402
from halo_frugal.collect import load_saved_pages  # noqa: E402
from halo_frugal.envfile import load_dotenv  # noqa: E402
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
from halo_frugal.schema import content_hash  # noqa: E402
from halo_frugal.sites import Matrix, Slot  # noqa: E402
from scale_train_data import (  # noqa: E402
    ARTIFACTS_SCALED,
    DEFAULT_RELEASE,
    _fake_matrix,
    _load_config,
    _reject_eval_overlap,
    _site_dir,
    _slot_from_entry,
)

DEFAULT_QUOTAS = {
    "exact_parameter": 4,
    "multi_hop": 12,
    "troubleshooting": 10,
    "abstention": 2,
}
DJANGO_QUOTAS = {
    "exact_parameter": 20,
    "multi_hop": 20,
    "troubleshooting": 15,
    "abstention": 10,
}
BATCH_CAP = {
    "exact_parameter": 4,
    "multi_hop": 5,
    "troubleshooting": 4,
    "abstention": 3,
}


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _existing_forbidden_questions() -> set[str]:
    seen: set[str] = set()
    for path in (
        ARTIFACTS_SCALED / "train_scaled.jsonl",
        ROOT / "project" / "artifacts" / "fresh_holdout" / "val.jsonl",
        DEFAULT_RELEASE / "val.jsonl",
        DEFAULT_RELEASE / "test.jsonl",
    ):
        if path.is_file():
            for row in read_jsonl(path):
                seen.add(_norm_q(str(row.get("question", ""))))
    return seen


def _generate_site(
    entry: dict[str, Any],
    slot: Slot,
    matrix: Matrix,
    client: ChatCompletionsClient,
    existing_qs: set[str],
    seed: int,
    batch_pages: int = 6,
    max_batches: int = 7,
) -> dict[str, Any]:
    saved = load_saved_pages(_site_dir(entry))
    pages = finalization_pages(saved, slot, matrix)
    corpus = {p.url: p.markdown for p in pages}
    counts = {name: Counter(dict.fromkeys(TARGETS, 0)) for name in ("discovered", "verified", "duplicates", "accepted")}
    failures: Counter = Counter()
    rows: dict[str, dict[str, Any]] = {}

    cache = ARTIFACTS_SCALED / "mistral_writer_cache"
    cache.mkdir(parents=True, exist_ok=True)
    cand_dir = ARTIFACTS_SCALED / "mistral_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    quotas = dict(DJANGO_QUOTAS if slot.site == "django" else DEFAULT_QUOTAS)
    usable = [p for p in pages if len(p.markdown.strip()) >= 200]
    ordered = sorted(usable, key=lambda p: content_hash(f"mistral-train-v5-{seed}\n{p.url}"))
    batches = [
        ordered[i : i + batch_pages]
        for i in range(0, len(ordered), batch_pages)
        if len(ordered[i : i + batch_pages]) >= 2
    ]
    if len(ordered) >= batch_pages + 3:
        batches.extend(
            ordered[i : i + batch_pages]
            for i in range(3, len(ordered), batch_pages)
            if len(ordered[i : i + batch_pages]) >= 2
        )
    site_cap = max(max_batches, 12) if slot.site == "django" else max_batches
    batches = batches[:site_cap]

    calls = 0
    for idx, chunk in enumerate(batches):
        missing = {
            k: min(BATCH_CAP[k], quotas[k] - counts["accepted"][k])
            for k in quotas
            if counts["accepted"][k] < quotas[k]
        }
        if not missing:
            break
        batch = [replace(p, markdown=p.markdown[:FINALIZATION_PASSAGE_CHARS]) for p in chunk]
        messages = _messages(slot, batch, seed + 1000 + idx, missing)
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
                print(f"[mistral-train] WARN {slot.site} batch {idx}: {exc}", file=sys.stderr, flush=True)
                continue
            cached.write_text(json.dumps({"content": content}, ensure_ascii=False) + "\n", encoding="utf-8")
            calls += 1
        offered = {p.url: p.markdown for p in batch}
        normalized = _normalize_mistral_content(content, offered)
        before_ids = set(rows.keys())
        _accept_finalization_rows(normalized, slot, corpus, offered, rows, counts, failures)
        # Drop any newly accepted row whose question already exists in train_scaled/val/test/holdout
        for rid in list(rows.keys()):
            if rid in before_ids:
                continue
            if _norm_q(str(rows[rid].get("question", ""))) in existing_qs:
                qtype = rows[rid].get("question_type", "")
                del rows[rid]
                if qtype in counts["accepted"]:
                    counts["accepted"][qtype] = max(0, counts["accepted"][qtype] - 1)
                counts["duplicates"][qtype] += 1
            else:
                rows[rid]["writer_model"] = client.settings.model

    write_jsonl(cand_dir / f"{slot.site}.jsonl", list(rows.values()))
    summary = {
        "site": slot.site,
        "eligible_pages": len(pages),
        "accepted_total": len(rows),
        "accepted": dict(counts["accepted"]),
        "target": quotas,
        "calls_made": calls,
        "top_failures": failures.most_common(5),
    }
    print(f"[mistral-train] DONE {slot.site}: accepted={len(rows)} ({dict(counts['accepted'])})", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mistral-large-2512")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-batches", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_SCALED / "mistral_train_rows.jsonl")
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    cfg = _load_config()
    entries = list(cfg["sites"])
    _reject_eval_overlap(entries)
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)
    client = _mistral_client(args.model)
    existing_qs = _existing_forbidden_questions()
    print(f"[mistral-train] Model={args.model} sites={len(entries)} existing_dedup_qs={len(existing_qs)}", flush=True)

    summaries: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(_generate_site, e, s, matrix, client, existing_qs, args.seed + i * 31, 6, args.max_batches)
            for i, (e, s) in enumerate(zip(entries, slots))
        ]
        for fut in as_completed(futs):
            summaries.append(fut.result())

    # Combine deduplicated rows across all sites
    cand_dir = ARTIFACTS_SCALED / "mistral_candidates"
    combined: list[dict[str, Any]] = []
    seen_q = set(existing_qs)
    seen_id: set[str] = set()
    by_type: Counter = Counter()
    by_site: Counter = Counter()
    for entry in entries:
        p = cand_dir / f"{entry['site']}.jsonl"
        if not p.is_file():
            continue
        for row in read_jsonl(p):
            rid = str(row["id"])
            nq = _norm_q(str(row.get("question", "")))
            if rid in seen_id or nq in seen_q:
                continue
            seen_id.add(rid)
            seen_q.add(nq)
            combined.append(row)
            by_type[row["question_type"]] += 1
            by_site[row["site"]] += 1

    write_jsonl(args.output, combined)
    out_summary = {
        "model": args.model,
        "rows_total": len(combined),
        "by_type": dict(by_type),
        "by_site": dict(by_site),
        "sites": sorted(summaries, key=lambda x: x["site"]),
    }
    summary_path = ARTIFACTS_SCALED / "mistral_train_summary.json"
    summary_path.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mistral-train] SAVED {len(combined)} rows -> {args.output} | by_type={dict(by_type)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
