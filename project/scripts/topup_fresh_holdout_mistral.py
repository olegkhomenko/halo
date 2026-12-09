"""Top up multi_hop and abstention rows in the Mistral open-licensed fresh holdout."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))
sys.path.insert(0, str(ROOT / "project" / "scripts"))

from build_fresh_open_holdout import (  # noqa: E402
    DEFAULT_RELEASE,
    OUT_DIR,
    SCALED_TRAIN,
    _fake_matrix,
    _load_config,
    _mistral_client,
    _normalize_mistral_content,
    _site_dir,
    _slot_from_entry,
)
from halo_frugal.clean import finalization_pages  # noqa: E402
from halo_frugal.collect import load_saved_pages  # noqa: E402
from halo_frugal.envfile import load_dotenv  # noqa: E402
from halo_frugal.finalize import BASE_MODEL, QuestionSet  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    FINALIZATION_PASSAGE_CHARS,
    TARGETS,
    _accept_finalization_rows,
    read_jsonl,
    write_jsonl,
)
from halo_frugal.index_store import build_index  # noqa: E402


def _topup_site(entry, slot, matrix, client) -> dict:
    saved = load_saved_pages(_site_dir(entry))
    pages = [p for p in finalization_pages(saved, slot, matrix) if len(p.markdown.strip()) >= 300]
    corpus = {p.url: p.markdown for p in pages}
    cand_path = OUT_DIR / "candidates" / f"{slot.site}.jsonl"
    existing = read_jsonl(cand_path) if cand_path.is_file() else []
    rows = {r["id"]: r for r in existing}
    counts = {name: Counter(dict.fromkeys(TARGETS, 0)) for name in ("discovered", "verified", "duplicates", "accepted")}
    for r in existing:
        counts["accepted"][r["question_type"]] += 1
    failures: Counter = Counter()

    # Pass A: targeted multi_hop across 2 distinct pages
    target_mh = 7
    target_abs = 6
    page_chunks = [pages[i : i + 6] for i in range(0, min(len(pages), 24), 6) if len(pages[i : i + 6]) >= 2]
    for idx, chunk in enumerate(page_chunks):
        need_mh = max(0, target_mh - counts["accepted"]["multi_hop"])
        need_abs = max(0, target_abs - counts["accepted"]["abstention"])
        if need_mh == 0 and need_abs == 0:
            break
        batch = [replace(p, markdown=p.markdown[:FINALIZATION_PASSAGE_CHARS]) for p in chunk]
        offered = {p.url: p.markdown for p in batch}
        doc_blob = "\n\n".join(f"URL: {p.url}\n{p.markdown[:4500]}" for p in batch)
        prompt = (
            f"Create verified evaluation questions for the {slot.site} documentation below. Return ONLY strict JSON "
            'of the form {"records": [...]}.\n'
            f"Generate up to {min(4, need_mh)} `multi_hop` records and up to {min(4, need_abs)} `abstention` records.\n\n"
            "STRICT RULES:\n"
            '1. For `multi_hop`: MUST combine facts from TWO DIFFERENT URLs in the provided docs (use the exact URL string from the `URL:` header with NO `#anchor` fragment). '
            'Each quote MUST be an EXACT verbatim substring >= 50 characters copied from that page. '
            'Set `"is_answerable": true`, `"question_type": "multi_hop"`, `"gold_quotes": [{"url": "<url1>", "quote": "<exact verbatim >=50 chars from url1>"}, {"url": "<url2>", "quote": "<exact verbatim >=50 chars from url2>"}]` '
            '(two DIFFERENT urls!), `"gold_urls": ["<url1>", "<url2>"]`, `"required_facts": ["<exact substring of quote1>", "<exact substring of quote2>"]`, and `"answer"` combining both facts.\n'
            '2. For `abstention`: Ask about a plausible-sounding flag, setting, or feature NOT mentioned ANYWHERE in the docs. '
            'The question MUST enclose the specific missing feature/flag name in double quotes (e.g. `Does httpx support the "--quantum-retry" flag?`). '
            'Set `"is_answerable": false`, `"question_type": "abstention"`, `"answer": "The supplied documentation does not contain that information."`, `"required_facts": []`, `"gold_quotes": []`, `"gold_urls": ["<one related URL from the provided docs above>"]`.\n\n'
            f"DOCUMENTATION:\n{doc_blob}"
        )
        try:
            content = client.complete([
                {"role": "system", "content": "Output strict JSON only. Every quote must be copied character-for-character verbatim from the given URL."},
                {"role": "user", "content": prompt},
            ])
        except Exception as exc:
            failures[f"err:{type(exc).__name__}"] += 1
            continue
        norm = _normalize_mistral_content(content, offered)
        _accept_finalization_rows(norm, slot, corpus, offered, rows, counts, failures)

    write_jsonl(cand_path, list(rows.values()))
    print(f"[topup] {slot.site:10s} total={len(rows):2d} {dict(counts['accepted'])} top_fail={failures.most_common(2)}", flush=True)
    return {"site": slot.site, "accepted": dict(counts["accepted"]), "total": len(rows)}


def main() -> int:
    load_dotenv(ROOT / ".env")
    cfg = _load_config()
    entries = list(cfg["sites"])
    slots = [_slot_from_entry(e) for e in entries]
    matrix = _fake_matrix(cfg, slots)
    client = _mistral_client(cfg["writer_model"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_topup_site, e, s, matrix, client) for e, s in zip(entries, slots, strict=True)]
        for f in as_completed(futs):
            f.result()

    # Re-freeze manifest with full dedup against ALL existing splits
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
        for row in read_jsonl(OUT_DIR / "candidates" / f"{s.site}.jsonl"):
            if protected.overlap(row) or seen.overlap(row):
                overlaps += 1
                continue
            seen.add(row)
            row["split"] = "val"
            kept_rows.append(row)

    write_jsonl(OUT_DIR / "val.jsonl", kept_rows)
    build_index(all_docs, OUT_DIR / "index" / "val")
    files = {
        rel: hashlib.sha256((OUT_DIR / rel).read_bytes()).hexdigest()
        for rel in ("val.jsonl", "index/val/documents.json", "index/val/bm25.json", "index/val/hybrid.json")
    }
    manifest = {
        "profile": "finalization",
        "purpose": cfg["purpose"],
        "writer_provider": cfg["writer_provider"],
        "writer_model": cfg["writer_model"],
        "base_model": BASE_MODEL,
        "overlaps_dropped": overlaps,
        "indexed_pages": len(all_docs),
        "splits": {
            "val": {
                "rows": len(kept_rows),
                "by_type": dict(Counter(r["question_type"] for r in kept_rows)),
                "by_site": dict(Counter(r["site"] for r in kept_rows)),
            }
        },
        "files": files,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(kept_rows), "overlaps": overlaps, "pages": len(all_docs), "by_type": manifest["splits"]["val"]["by_type"], "by_site": manifest["splits"]["val"]["by_site"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
