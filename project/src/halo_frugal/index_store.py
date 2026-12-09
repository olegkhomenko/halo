"""Deterministic BM25 and hybrid lookup over cleaned documentation pages."""

from __future__ import annotations

import json
import math
import re
import threading
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9_]+")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
K1 = 1.5
B = 0.75
HYBRID_BM25 = 0.7
HYBRID_NGRAM = 0.3

_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: dict[Path, tuple[tuple[int, int, int, int], list[dict], dict[str, dict], dict]] = {}
_HYBRID_CACHE: dict[Path, tuple[tuple[int, int], dict[str, dict[str, int]]]] = {}


class PageNotFoundError(LookupError):
    """The address is not in this index."""


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def identifier_grams(text: str) -> dict[str, int]:
    """Character 3-gram counts over identifier-like tokens (flags, codes, parameter names)."""
    counts: dict[str, int] = {}
    for token in IDENTIFIER.findall(text):
        lowered = token.lower()
        grams = [lowered[index:index + 3] for index in range(len(lowered) - 2)]
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
    return counts


def _cosine(left: dict[str, int], right: dict[str, int]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[key] * right[key] for key in left.keys() & right.keys())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _title_of(markdown: str, url: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip() or url
    return url


def build_index(pages: list[dict[str, str]], out_dir: Path) -> None:
    """Write documents.json and bm25.json for one split. `pages` items have url and markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    documents = []
    stats = []
    df: dict[str, int] = {}
    total_len = 0
    for page in sorted(pages, key=lambda item: item["url"]):
        tokens = tokenize(page["markdown"])
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token in tf:
            df[token] = df.get(token, 0) + 1
        total_len += len(tokens)
        documents.append(
            {
                "url": page["url"],
                "title": _title_of(page["markdown"], page["url"]),
                "markdown": page["markdown"],
            }
        )
        stats.append({"url": page["url"], "len": len(tokens), "tf": tf})
    n = len(documents)
    avgdl = (total_len / n) if n else 0.0
    (out_dir / "documents.json").write_text(
        json.dumps(documents, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    payload = {"k1": K1, "b": B, "avgdl": avgdl, "n": n, "df": df, "docs": stats}
    (out_dir / "bm25.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    vectors = [
        {"url": page["url"], "grams": identifier_grams(page["markdown"])}
        for page in documents
    ]
    (out_dir / "hybrid.json").write_text(
        json.dumps(
            {"bm25_weight": HYBRID_BM25, "ngram_weight": HYBRID_NGRAM, "docs": vectors},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    resolved = out_dir.resolve()
    with _CACHE_LOCK:
        _INDEX_CACHE.pop(resolved, None)
        _HYBRID_CACHE.pop(resolved, None)


def _load(index_dir: Path) -> tuple[list[dict], dict[str, dict], dict]:
    resolved = index_dir.resolve()
    docs_path = resolved / "documents.json"
    bm25_path = resolved / "bm25.json"
    docs_stat = docs_path.stat()
    bm25_stat = bm25_path.stat()
    sig = (docs_stat.st_mtime_ns, docs_stat.st_size, bm25_stat.st_mtime_ns, bm25_stat.st_size)
    with _CACHE_LOCK:
        cached = _INDEX_CACHE.get(resolved)
        if cached is not None and cached[0] == sig:
            return cached[1], cached[2], cached[3]
    documents = json.loads(docs_path.read_text(encoding="utf-8"))
    stats = json.loads(bm25_path.read_text(encoding="utf-8"))
    by_url = {doc["url"]: doc for doc in documents}
    with _CACHE_LOCK:
        _INDEX_CACHE[resolved] = (sig, documents, by_url, stats)
    return documents, by_url, stats


def _load_hybrid(index_dir: Path) -> dict[str, dict[str, int]]:
    resolved = index_dir.resolve()
    hybrid_path = resolved / "hybrid.json"
    if not hybrid_path.is_file():
        raise ValueError("hybrid.json is missing; rebuild the index")
    st = hybrid_path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        cached = _HYBRID_CACHE.get(resolved)
        if cached is not None and cached[0] == sig:
            return cached[1]
    hybrid = json.loads(hybrid_path.read_text(encoding="utf-8"))
    gram_by_url = {item["url"]: item["grams"] for item in hybrid["docs"]}
    with _CACHE_LOCK:
        _HYBRID_CACHE[resolved] = (sig, gram_by_url)
    return gram_by_url


def _score(query_terms: list[str], doc: dict, stats: dict) -> float:
    n = stats["n"] or 1
    avgdl = stats["avgdl"] or 1.0
    k1 = stats["k1"]
    b = stats["b"]
    score = 0.0
    dl = doc["len"] or 0
    for term in query_terms:
        tf = doc["tf"].get(term, 0)
        if not tf:
            continue
        df = stats["df"].get(term, 0)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * dl / avgdl)
        score += idf * (tf * (k1 + 1.0)) / denom
    return score


def _hits(ranked: list[tuple[float, str]], by_url: dict[str, dict], k: int) -> list[dict]:
    hits = []
    for score, url in ranked:
        if score <= 0:
            continue
        body = by_url[url]["markdown"]
        hits.append(
            {
                "url": url,
                "title": by_url[url]["title"],
                "score": score,
                "snippet": body[:160],
            }
        )
        if len(hits) == k:
            break
    return hits


def search_docs(index_dir: Path, query: str, k: int = 5, mode: str = "bm25") -> list[dict]:
    """Return the same ordered hits for the same query, index, and mode."""
    if mode not in ("bm25", "hybrid"):
        raise ValueError(f"index mode {mode} is not available; use bm25 or hybrid")
    _documents, by_url, stats = _load(index_dir)
    terms = tokenize(query)
    bm25_scores = [(_score(terms, doc, stats), doc["url"]) for doc in stats["docs"]]
    if mode == "bm25":
        bm25_scores.sort(key=lambda item: (-item[0], item[1]))
        return _hits(bm25_scores, by_url, k)
    gram_by_url = _load_hybrid(index_dir)
    query_grams = identifier_grams(query)
    peak = max((score for score, _url in bm25_scores), default=0.0) or 1.0
    blended = []
    for bm25, url in bm25_scores:
        cosine = _cosine(query_grams, gram_by_url.get(url, {}))
        blended.append((HYBRID_BM25 * (bm25 / peak) + HYBRID_NGRAM * cosine, url))
    blended.sort(key=lambda item: (-item[0], item[1]))
    return _hits(blended, by_url, k)


def open_page(index_dir: Path, url: str) -> str:
    _documents, by_url, _stats = _load(index_dir)
    doc = by_url.get(url)
    if doc is not None:
        return doc["markdown"]
    raise PageNotFoundError(f"{url} is not in the index")
