"""Question writer, response cache, and pilot quotas.

The client posts to an OpenAI-compatible /chat/completions endpoint. Nebius Token
Factory is the default. Set OPENAI_BASE_URL, LLM_API_KEY, and LLM_MODEL to point
the same client at Mistral or OpenRouter.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from halo_frugal.clean import finalization_pages, is_finalization_site
from halo_frugal.envfile import WriterSettings
from halo_frugal.schema import SavedPage, content_hash, record_id, utc_now
from halo_frugal.sites import Matrix, Slot
from halo_frugal.verify import RecordCheckError, verify_record

PROMPT_VERSION = "pilot-2"
PUBLISHED_PROMPT_VERSION = "published-1"
SLICE_PROMPT_VERSION = "slice-1"
FINALIZATION_PROMPT_VERSION = "finalization-1"
FINALIZATION_BATCH_PAGES = 6
FINALIZATION_PASSAGE_CHARS = 6000
WRITER_SKIP_SEGMENTS = frozenset({"reference", "api", "api-reference", "_modules", "generated"})
# Kimi K3.1 Pro accepts 1,048,576 tokens. This character budget stays under that cap.
WRITER_INPUT_CHAR_BUDGET = 2_800_000
# Kimi K3.1 Pro always reasons. A short output cap returns an empty answer.
WRITER_MAX_TOKENS = 32000
WRITER_REASONING_EFFORT = "low"
TRAIN_QUOTAS = {
    "exact_parameter": 63,
    "multi_hop": 54,
    "troubleshooting": 45,
    "abstention": 18,
}
HELDOUT_QUOTAS = {
    "exact_parameter": 25,
    "multi_hop": 21,
    "troubleshooting": 17,
    "abstention": 7,
}
TARGETS = {
    "exact_parameter": 0.35,
    "multi_hop": 0.30,
    "troubleshooting": 0.25,
    "abstention": 0.10,
}
Transport = Callable[[str, dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]


class WriterError(RuntimeError):
    """The writer response could not be used."""


def _error_detail(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        detail = str(error.get("message") or error.get("type") or "")
    elif error:
        detail = str(error)
    else:
        detail = ""
    detail = detail.strip()
    if not detail:
        return ""
    return f": {detail[:300]}"


def locked_hub_id(artifacts_root: Path) -> str | None:
    """Hub id from a model-gate decision that has locked a winner."""
    path = artifacts_root / "model_gate" / "decision.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("locked"):
        return None
    model = data.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return None


def refuse_published(artifacts_root: Path) -> str:
    """Why a non-pilot generate must stop. Empty when the locked Hub id allows it."""
    if locked_hub_id(artifacts_root):
        return ""
    path = artifacts_root / "model_gate" / "decision.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("locked"):
            return "published splits are refused until the model gate records a locked Hub id"
    return "published train, val, and test splits are refused until the model gate locks a winner"


def published_locked(artifacts_root: Path) -> bool:
    return locked_hub_id(artifacts_root) is not None


def cache_key(model: str, seed: int, page_hashes: list[str], prompt_version: str = PROMPT_VERSION) -> str:
    hasher = hashlib.sha256()
    hasher.update(model.encode("utf-8"))
    hasher.update(str(seed).encode("utf-8"))
    hasher.update(prompt_version.encode("utf-8"))
    for digest in sorted(page_hashes):
        hasher.update(digest.encode("utf-8"))
    return hasher.hexdigest()


def writer_freeze_value(model: str, seed: int, prompt_version: str = PUBLISHED_PROMPT_VERSION) -> str:
    """Hash of the writer model, seed, and prompt version. Required before test generation."""
    payload = f"{model}\n{seed}\n{prompt_version}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def quotas_for_split(split: str) -> dict[str, int]:
    if split == "train":
        return dict(TRAIN_QUOTAS)
    if split in ("val", "test"):
        return dict(HELDOUT_QUOTAS)
    raise ValueError(f"no published quota for split {split}")


def _urllib_transport(url: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
    stream_body = dict(body)
    stream_body["stream"] = True
    payload = json.dumps(stream_body).encode("utf-8")
    delays = (5, 15, 30)
    last_exc: Exception | None = None
    for attempt in range(len(delays) + 1):
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                ctype = response.headers.get("Content-Type", "")
                if "text/event-stream" not in ctype:
                    raw = response.read().decode("utf-8")
                    return response.status, json.loads(raw) if raw else {}
                parts: list[str] = []
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk_str = line[5:].strip()
                    if not chunk_str or chunk_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        parts.append(piece)
                return response.status, {"choices": [{"message": {"content": "".join(parts)}}]}
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < len(delays):
                time.sleep(delays[attempt])
                last_exc = exc
                continue
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                err_payload = {"error": raw}
            return exc.code, err_payload
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            if attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise
    assert last_exc is not None
    raise last_exc


class ChatCompletionsClient:
    """Provider-agnostic chat client. `transport` replaces the network in tests."""

    def __init__(self, settings: WriterSettings, transport: Transport | None = None) -> None:
        self.settings = settings
        self._transport = transport or _urllib_transport

    def complete(self, messages: list[dict[str, str]]) -> str:
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        body: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": 0,
            "max_tokens": WRITER_MAX_TOKENS,
            "messages": messages,
        }
        if "mistral.ai" not in self.settings.base_url.lower():
            body["reasoning_effort"] = WRITER_REASONING_EFFORT
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        status, payload = self._transport(url, body, headers)
        if status != 200:
            raise WriterError(f"writer returned HTTP {status}{_error_detail(payload)}")
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise WriterError("writer response has no message content") from exc
        if not isinstance(content, str) or not content.strip():
            raise WriterError("writer returned an empty answer")
        return content


_JSON_ESCAPES = set('"\\/bfnrt')


def _loosen_json_escapes(text: str) -> str:
    """Drop backslashes that are not JSON escapes. Writers emit markdown \\_ inside quotes."""
    out: list[str] = []
    index = 0
    while index < len(text):
        if text[index] != "\\":
            out.append(text[index])
            index += 1
            continue
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if nxt in _JSON_ESCAPES:
            out.append(text[index : index + 2])
            index += 2
            continue
        if (
            nxt == "u"
            and index + 6 <= len(text)
            and all(char in "0123456789abcdefABCDEF" for char in text[index + 2 : index + 6])
        ):
            out.append(text[index : index + 6])
            index += 6
            continue
        index += 1
    return "".join(out)


def parse_records(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = json.loads(_loosen_json_escapes(text))
    if isinstance(data, dict):
        data = data.get("records", data.get("rows"))
    if not isinstance(data, list):
        raise WriterError("writer JSON is not a list of records")
    return data


def _messages(slot: Slot, pages: list[SavedPage], seed: int, quotas: dict[str, int]) -> list[dict[str, str]]:
    blocks = [f"URL: {page.url}\n{page.markdown}" for page in sorted(pages, key=lambda page: page.url)]
    asked = ", ".join(f"{count + 3} {name}" for name, count in quotas.items())
    system = (
        "You write documentation exam questions. Return one JSON object with a records array. "
        "Each record has question_type, question, answer, required_facts, and gold_quotes. "
        "question_type is exact_parameter, multi_hop, troubleshooting, or abstention. "
        "Copy every quote verbatim from the page text under its URL. "
        "Each quote is at least 40 characters. Do not add backslashes. "
        "required_facts has 1 to 3 strings, and each string appears inside a quote. "
        "exact_parameter and troubleshooting each have one gold_quotes entry. "
        "multi_hop has gold_quotes from at least two different urls. "
        "abstention has empty required_facts, empty gold_quotes, gold_urls of examined pages, "
        "and the missing fact inside double quotes in the question. "
        "The missing fact must not appear in the pages. "
        "The abstention answer must say the documentation does not contain the fact."
    )
    user = (
        f"seed: {seed}\ndomain: {slot.domain}\nsite: {slot.site}\nsplit: {slot.split}\n"
        f"Write these records: {asked}.\n\n" + "\n\n".join(blocks)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_candidate(raw: dict[str, Any], slot: Slot) -> dict[str, Any]:
    question_type = raw.get("question_type", raw.get("type"))
    if not isinstance(question_type, str) or not question_type.strip():
        raise KeyError("question_type")
    question_type = question_type.strip()
    question = str(raw.get("question", "")).strip()
    question = question.replace("\u201c", '"').replace("\u201d", '"').replace("\u201e", '"')
    record: dict[str, Any] = {
        "id": record_id(slot.domain, slot.site, question, question_type),
        "domain": slot.domain,
        "site": slot.site,
        "split": slot.split,
        "question_type": question_type,
        "question": question,
        "answer": str(raw.get("answer", "")).strip(),
        "required_facts": list(raw.get("required_facts") or []),
        "gold_quotes": list(raw.get("gold_quotes") or []),
        "gold_urls": list(raw.get("gold_urls") or []),
        "is_answerable": question_type != "abstention",
    }
    if question_type == "abstention":
        record["required_facts"] = []
        record["gold_quotes"] = []
        record["is_answerable"] = False
    else:
        urls: list[str] = []
        for entry in record["gold_quotes"]:
            url = entry["url"]
            if url not in urls:
                urls.append(url)
        record["gold_urls"] = urls
        record["is_answerable"] = True
    return record


def _dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for record in records:
        key = " ".join(record["question"].lower().split())
        current = chosen.get(key)
        if current is None or record["id"] < current["id"]:
            chosen[key] = record
    return list(chosen.values())


def _shares_ok(records: list[dict[str, Any]]) -> bool:
    total = len(records)
    if total == 0:
        return False
    counts = Counter(record["question_type"] for record in records)
    for question_type, target in TARGETS.items():
        share = counts[question_type] / total
        if abs(share - target) > 0.05:
            return False
    return True


def _select(records: list[dict[str, Any]], quotas: dict[str, int]) -> tuple[list[dict[str, Any]], list[str]]:
    problems: list[str] = []
    chosen: list[dict[str, Any]] = []
    for question_type, quota in quotas.items():
        pool = sorted(
            (record for record in records if record["question_type"] == question_type),
            key=lambda record: record["id"],
        )
        if len(pool) < quota:
            problems.append(f"{question_type}: have {len(pool)}, need {quota}")
        chosen.extend(pool[:quota])
    if not problems and not _shares_ok(chosen):
        problems.append("question type shares are outside 5 percentage points of 35/30/25/10")
    return chosen, problems


def pages_for_writer(pages: list[SavedPage]) -> list[SavedPage]:
    """Drop auto-generated API pages before the writer sees them."""
    kept: list[SavedPage] = []
    for page in pages:
        segments = {part.lower() for part in urlsplit(page.url).path.split("/") if part}
        if segments & WRITER_SKIP_SEGMENTS:
            continue
        kept.append(page)
    return kept


def fit_writer_pages(
    pages: list[SavedPage],
    budget: int = WRITER_INPUT_CHAR_BUDGET,
) -> list[SavedPage]:
    """Keep every page when the set fits. Otherwise keep the shorter pages that fit."""
    if sum(len(page.markdown) for page in pages) <= budget:
        return pages
    fitted: list[SavedPage] = []
    total = 0
    for page in sorted(pages, key=lambda item: (len(item.markdown), item.url)):
        size = len(page.markdown)
        if total + size > budget:
            break
        fitted.append(page)
        total += size
    return fitted


def load_kept_pages(directory: Path) -> list[SavedPage]:
    path = directory / "pages.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [SavedPage.from_json(item) for item in data["pages"] if item.get("kept")]


def active_directory(raw_root: Path, manifest: dict, slot: Slot) -> Path:
    matches = [
        entry
        for entry in manifest["sites"]
        if entry["domain"] == slot.domain and entry["site"] == slot.site and entry.get("active")
    ]
    if matches:
        return raw_root / matches[-1]["storage"]
    return raw_root / slot.domain / slot.site


def resolve_verbatim_span(text: str, source: str) -> str:
    """Return the source span that matches text, allowing whitespace to differ."""
    if text in source:
        return text
    tokens = text.split()
    if not tokens:
        return text
    match = re.search(r"\s+".join(re.escape(token) for token in tokens), source)
    if match is None:
        return text
    return match.group(0)


def _snap_record(record: dict[str, Any], pages_by_url: dict[str, str]) -> None:
    quotes = []
    for entry in record["gold_quotes"]:
        if not isinstance(entry, dict):
            quotes.append(entry)
            continue
        page = pages_by_url.get(entry.get("url"))
        quote = entry.get("quote")
        if isinstance(page, str) and isinstance(quote, str):
            quote = resolve_verbatim_span(quote, page)
        quotes.append({**entry, "quote": quote})
    record["gold_quotes"] = quotes
    facts = []
    for fact in record["required_facts"]:
        if not isinstance(fact, str):
            facts.append(fact)
            continue
        snapped = fact
        for entry in quotes:
            quote = entry.get("quote") if isinstance(entry, dict) else None
            if not isinstance(quote, str):
                continue
            candidate = resolve_verbatim_span(fact, quote)
            if candidate in quote:
                snapped = candidate
                break
        facts.append(snapped)
    record["required_facts"] = facts


def generate_site(
    *,
    slot: Slot,
    pages: list[SavedPage],
    quotas: dict[str, int],
    seed: int,
    client: ChatCompletionsClient,
    cache_dir: Path,
    prompt_version: str = PROMPT_VERSION,
) -> tuple[list[dict[str, Any]], list[str]]:
    pages_by_url = {page.url: page.markdown for page in pages}
    hashes = [page.content_hash or content_hash(page.markdown) for page in pages]
    key = cache_key(client.settings.model, seed, hashes, prompt_version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{key}.json"
    content = ""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8")).get("content")
        if isinstance(cached, str) and cached.strip():
            content = cached
    if not content:
        try:
            content = client.complete(_messages(slot, pages, seed, quotas))
        except WriterError as exc:
            return [], [f"{slot.site}: {exc}"]
        cache_path.write_text(json.dumps({"content": content}, ensure_ascii=False) + "\n", encoding="utf-8")
    verified: list[dict[str, Any]] = []
    failures: list[str] = []
    try:
        candidates = parse_records(content)
    except (WriterError, json.JSONDecodeError) as exc:
        return [], [f"{slot.site}: {exc}"]
    for raw in candidates:
        try:
            record = normalize_candidate(raw, slot)
            _snap_record(record, pages_by_url)
            verify_record(record, pages_by_url)
        except (RecordCheckError, KeyError, TypeError, ValueError) as exc:
            failures.append(str(exc))
            continue
        verified.append(record)
    chosen, problems = _select(_dedupe(verified), quotas)
    return chosen, failures + problems


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in sorted(records, key=lambda item: item["id"])]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def generate_pilot(
    *,
    slots: tuple[Slot, ...],
    matrix: Matrix,
    raw_root: Path,
    artifacts_root: Path,
    client: ChatCompletionsClient,
    seed: int = 0,
) -> int:
    """Write pilot JSONL files. Returns 0 when every site fills its quota."""
    manifest_path = raw_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"sites": []}
    pilot_dir = artifacts_root / "pilot"
    cache_dir = artifacts_root / "writer_cache"
    shortfalls: dict[str, list[str]] = {}
    for slot in slots:
        pages = load_kept_pages(active_directory(raw_root, manifest, slot))
        if not pages:
            shortfalls[slot.site] = ["no kept pages; run crawl_matrix.py --pilot first"]
            continue
        records, notes = generate_site(
            slot=slot,
            pages=pages,
            quotas=matrix.pilot_quotas,
            seed=seed,
            client=client,
            cache_dir=cache_dir,
        )
        if len(records) != matrix.pilot_rows:
            shortfalls[slot.site] = notes or [f"wrote {len(records)} of {matrix.pilot_rows}"]
            continue
        write_jsonl(pilot_dir / f"{slot.site}.jsonl", records)
    if shortfalls:
        pilot_dir.mkdir(parents=True, exist_ok=True)
        (pilot_dir / "shortfall.json").write_text(
            json.dumps(shortfalls, indent=2) + "\n",
            encoding="utf-8",
        )
        return 1
    stale = pilot_dir / "shortfall.json"
    if stale.is_file():
        stale.unlink()
    return 0


def _store_slice_shortfall(slice_dir: Path, failed: dict[str, list[str]], filled: list[str]) -> None:
    """Keep shortfalls for sites this call did not fill. A filled site drops out."""
    path = slice_dir / "shortfall.json"
    current: dict[str, list[str]] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            current = {str(key): notes for key, notes in loaded.items() if isinstance(notes, list)}
    for site in filled:
        current.pop(site, None)
    current.update(failed)
    if not current:
        if path.is_file():
            path.unlink()
        return
    slice_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def generate_slice(
    *,
    slots: tuple[Slot, ...],
    matrix: Matrix,
    raw_root: Path,
    artifacts_root: Path,
    client: ChatCompletionsClient,
    seed: int = 0,
) -> int:
    """Write one JSONL per named site. Returns 0 when every site fills the pilot quota."""
    manifest = _load_manifest(raw_root)
    slice_dir = artifacts_root / "slice"
    cache_dir = artifacts_root / "writer_cache"
    shortfalls: dict[str, list[str]] = {}
    filled: list[str] = []
    for slot in slots:
        pages = fit_writer_pages(
            pages_for_writer(load_kept_pages(active_directory(raw_root, manifest, slot)))
        )
        if not pages:
            shortfalls[slot.site] = ["no kept pages left for the writer"]
            continue
        records, notes = generate_site(
            slot=slot,
            pages=pages,
            quotas=matrix.pilot_quotas,
            seed=seed,
            client=client,
            cache_dir=cache_dir,
            prompt_version=SLICE_PROMPT_VERSION,
        )
        if len(records) != matrix.pilot_rows:
            shortfalls[slot.site] = notes or [f"wrote {len(records)} of {matrix.pilot_rows}"]
            continue
        write_jsonl(slice_dir / f"{slot.site}.jsonl", records)
        filled.append(slot.site)
    _store_slice_shortfall(slice_dir, shortfalls, filled)
    return 1 if shortfalls else 0


def _cached_writer_content(path: Path) -> str:
    response = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(response, dict) or not isinstance(response.get("content"), str) or not response["content"].strip():
        raise ValueError(f"invalid writer cache: {path}")
    return response["content"]


def _accept_finalization_rows(
    content: str, slot: Slot, corpus: dict[str, str], offered: dict[str, str],
    rows: dict[str, dict], counts: dict[str, Counter], failures: Counter,
) -> None:
    try:
        candidates = parse_records(content)
    except (WriterError, ValueError) as exc:
        failures[str(exc)] += 1
        return
    for raw in candidates:
        if not isinstance(raw, dict):
            failures["invalid record"] += 1
            continue
        kind = raw.get("question_type", raw.get("type"))
        if kind not in TARGETS:
            failures["unknown question type"] += 1
            continue
        counts["discovered"][kind] += 1
        try:
            if kind == "abstention" and (raw.get("required_facts") or raw.get("gold_quotes")):
                raise ValueError("abstention contains fabricated evidence")
            record = normalize_candidate(raw, slot)
            _snap_record(record, offered)
            verify_record(record, offered)
            if kind == "abstention":
                verify_record(record, corpus)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            failures[str(exc)] += 1
            continue
        counts["verified"][kind] += 1
        key = " ".join(record["question"].lower().split())
        if key in rows:
            counts["duplicates"][kind] += 1
            continue
        rows[key] = record
        counts["accepted"][kind] += 1


def generate_finalization(
    *, slots: tuple[Slot, ...], matrix: Matrix, raw_root: Path, artifacts_root: Path,
    output_dir: Path, client: ChatCompletionsClient, seed: int, cache_only: bool = False,
) -> None:
    """Stage verified candidates and per-site counts, retaining partials and surplus for assembly."""
    if not slots or any(not is_finalization_site(slot, matrix) for slot in slots):
        raise ValueError("finalization requires named held-out sites")
    scratch = output_dir / "candidates"
    scratch.mkdir(parents=True, exist_ok=True)
    cache = output_dir / "writer_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for slot in slots:
        primary = raw_root / slot.domain / slot.site
        saved = load_kept_pages(primary)
        pages = finalization_pages(saved, slot, matrix)
        corpus = {page.url: page.markdown for page in pages}
        counts = {name: Counter(dict.fromkeys(TARGETS, 0)) for name in ("discovered", "verified", "duplicates", "accepted")}
        failures: Counter = Counter()
        rows: dict[str, dict] = {}
        requests_used: list[dict[str, str]] = []
        reason = None
        if len(pages) < matrix.min_kept_pages:
            reason = f"{len(pages)} eligible primary pages; minimum {matrix.min_kept_pages}"
        else:
            # Previously paid slice output may contain re-usable evidence. Check it against today's inputs.
            legacy_pages = fit_writer_pages(pages_for_writer(saved))
            model = client.settings.model
            legacy_key = cache_key(model, seed, [page.content_hash or content_hash(page.markdown)
                                                   for page in legacy_pages], SLICE_PROMPT_VERSION)
            legacy = artifacts_root / "writer_cache" / f"{legacy_key}.json"
            if legacy.is_file():
                offered = {page.url: page.markdown for page in legacy_pages if page.url in corpus}
                _accept_finalization_rows(_cached_writer_content(legacy), slot, corpus, offered, rows, counts, failures)
                requests_used.append({"profile": SLICE_PROMPT_VERSION, "request_digest": legacy_key})
            ordered = sorted(pages_for_writer(pages), key=lambda p: content_hash(f"{seed}\n{p.url}"))
            for start in range(0, len(ordered), FINALIZATION_BATCH_PAGES):
                missing = {kind: target - counts["accepted"][kind] for kind, target in matrix.pilot_quotas.items()
                           if counts["accepted"][kind] < target}
                if not missing:
                    break
                batch = [replace(page, markdown=page.markdown[:FINALIZATION_PASSAGE_CHARS])
                         for page in ordered[start:start + FINALIZATION_BATCH_PAGES]]
                messages = _messages(slot, batch, seed, missing)
                key = content_hash(json.dumps([FINALIZATION_PROMPT_VERSION, client.settings.base_url,
                                               model, messages], ensure_ascii=False))
                cached = cache / f"{key}.json"
                if cached.is_file():
                    content = _cached_writer_content(cached)
                else:
                    if cache_only:
                        raise WriterError(f"{slot.site}: missing cached writer response {key}")
                    if not model or not client.settings.api_key:
                        raise WriterError(f"{slot.site}: set writer model and credentials for a required request")
                    content = client.complete(messages)
                    cached.write_text(json.dumps({"content": content}, ensure_ascii=False) + "\n", encoding="utf-8")
                requests_used.append({"profile": FINALIZATION_PROMPT_VERSION, "request_digest": key})
                offered = {page.url: page.markdown for page in batch}
                _accept_finalization_rows(content, slot, corpus, offered, rows, counts, failures)
            if any(counts["accepted"][kind] < target for kind, target in matrix.pilot_quotas.items()):
                reason = "eligible pages exhausted before every question type filled"
        write_jsonl(scratch / f"{slot.site}.jsonl", list(rows.values()))
        report = {"site": slot.site, "seed": seed, "writer_model": client.settings.model,
                  "eligible_pages": len(pages), "reason": reason, **counts, "quota": matrix.pilot_quotas,
                  "failures": failures, "requests": requests_used}
        (scratch / f"{slot.site}.shortfall.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )


def _load_manifest(raw_root: Path) -> dict[str, Any]:
    path = raw_root / "manifest.json"
    if not path.is_file():
        return {"sites": [], "writer_freeze": None, "regenerations": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(raw_root: Path, manifest: dict[str, Any]) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    (raw_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _generate_one_split(
    *,
    split: str,
    slots: tuple[Slot, ...],
    raw_root: Path,
    manifest: dict[str, Any],
    client: ChatCompletionsClient,
    cache_dir: Path,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    quotas = quotas_for_split(split)
    records: list[dict[str, Any]] = []
    shortfalls: dict[str, list[str]] = {}
    for slot in slots:
        if slot.split != split:
            continue
        pages = load_kept_pages(active_directory(raw_root, manifest, slot))
        if not pages:
            shortfalls[slot.site] = ["no kept pages; crawl this site before generating the published split"]
            continue
        chosen, notes = generate_site(
            slot=slot,
            pages=pages,
            quotas=quotas,
            seed=seed,
            client=client,
            cache_dir=cache_dir,
            prompt_version=PUBLISHED_PROMPT_VERSION,
        )
        expected = sum(quotas.values())
        if len(chosen) != expected:
            shortfalls[slot.site] = notes or [f"wrote {len(chosen)} of {expected}"]
            continue
        records.extend(chosen)
    return records, shortfalls


def generate_published(
    *,
    slots: tuple[Slot, ...],
    raw_root: Path,
    artifacts_root: Path,
    client: ChatCompletionsClient,
    splits: tuple[str, ...],
    seed: int = 0,
    regenerate_all: bool = False,
) -> tuple[int, str]:
    """Write train, val, and test JSONL. Test rows require a matching writer_freeze."""
    refusal = refuse_published(artifacts_root)
    if refusal:
        return 1, refusal
    requested = tuple(split for split in ("train", "val", "test") if split in splits)
    if not requested:
        return 1, "name at least one of train, val, or test"
    manifest = _load_manifest(raw_root)
    freeze = writer_freeze_value(client.settings.model, seed, PUBLISHED_PROMPT_VERSION)
    test_only = requested == ("test",)
    if test_only and not regenerate_all and manifest.get("writer_freeze") != freeze:
        return 1, "test generation requires a matching writer_freeze; pass --regenerate-all to replace it"
    dataset_dir = artifacts_root / "dataset"
    cache_dir = artifacts_root / "writer_cache"
    shortfalls: dict[str, list[str]] = {}
    if test_only and regenerate_all:
        manifest.setdefault("regenerations", []).append(
            {
                "at": utc_now(),
                "note": "regenerate-all",
                "previous_writer_freeze": manifest.get("writer_freeze"),
            }
        )
        manifest["writer_freeze"] = freeze
        _save_manifest(raw_root, manifest)
    for split in ("train", "val"):
        if split not in requested:
            continue
        records, problems = _generate_one_split(
            split=split,
            slots=slots,
            raw_root=raw_root,
            manifest=manifest,
            client=client,
            cache_dir=cache_dir,
            seed=seed,
        )
        if problems:
            shortfalls.update(problems)
            break
        write_jsonl(dataset_dir / f"{split}.jsonl", records)
    if shortfalls:
        _write_shortfall(dataset_dir, shortfalls)
        return 1, "published generation did not fill every site quota; see project/artifacts/dataset/shortfall.json"
    if "train" in requested or "val" in requested:
        if regenerate_all:
            manifest.setdefault("regenerations", []).append(
                {
                    "at": utc_now(),
                    "note": "regenerate-all",
                    "previous_writer_freeze": manifest.get("writer_freeze"),
                }
            )
        manifest["writer_freeze"] = freeze
        _save_manifest(raw_root, manifest)
    if "test" in requested:
        records, problems = _generate_one_split(
            split="test",
            slots=slots,
            raw_root=raw_root,
            manifest=manifest,
            client=client,
            cache_dir=cache_dir,
            seed=seed,
        )
        if problems:
            _write_shortfall(dataset_dir, problems)
            return 1, "published generation did not fill every site quota; see project/artifacts/dataset/shortfall.json"
        write_jsonl(dataset_dir / "test.jsonl", records)
    stale = dataset_dir / "shortfall.json"
    if stale.is_file():
        stale.unlink()
    names = ", ".join(requested)
    return 0, f"wrote published {names}"


def _write_shortfall(dataset_dir: Path, shortfalls: dict[str, list[str]]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "shortfall.json").write_text(
        json.dumps(shortfalls, indent=2) + "\n",
        encoding="utf-8",
    )
