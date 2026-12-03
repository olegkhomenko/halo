"""Question writer, response cache, and pilot quotas.

The client posts to an OpenAI-compatible /chat/completions endpoint. Nebius Token
Factory is the default. Set OPENAI_BASE_URL, LLM_API_KEY, and LLM_MODEL to point
the same client at Mistral or OpenRouter.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from halo_frugal.envfile import WriterSettings
from halo_frugal.schema import SavedPage, content_hash, record_id, utc_now
from halo_frugal.sites import Matrix, Slot
from halo_frugal.verify import RecordCheckError, verify_record

PROMPT_VERSION = "pilot-1"
PUBLISHED_PROMPT_VERSION = "published-1"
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
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read().decode("utf-8")
        return response.status, json.loads(raw) if raw else {}


class ChatCompletionsClient:
    """Provider-agnostic chat client. `transport` replaces the network in tests."""

    def __init__(self, settings: WriterSettings, transport: Transport | None = None) -> None:
        self.settings = settings
        self._transport = transport or _urllib_transport

    def complete(self, messages: list[dict[str, str]]) -> str:
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.settings.model,
            "temperature": 0,
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        status, payload = self._transport(url, body, headers)
        if status != 200:
            raise WriterError(f"writer returned HTTP {status}")
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise WriterError("writer response has no message content") from exc


def parse_records(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("records", data.get("rows"))
    if not isinstance(data, list):
        raise WriterError("writer JSON is not a list of records")
    return data


def _messages(slot: Slot, pages: list[SavedPage], seed: int, quotas: dict[str, int]) -> list[dict[str, str]]:
    blocks = [f"URL: {page.url}\n{page.markdown}" for page in sorted(pages, key=lambda page: page.url)]
    quota_text = ", ".join(f"{count} {name}" for name, count in quotas.items())
    system = (
        "You write documentation exam questions. Return one JSON object with a records array. "
        "Copy every quote verbatim from the page text under its URL. "
        "exact_parameter and troubleshooting each have one gold_quotes entry. "
        "multi_hop has gold_quotes from at least two different urls. "
        "abstention has empty required_facts, empty gold_quotes, gold_urls of examined pages, "
        "and the missing fact inside double quotes in the question. "
        "The abstention answer must say the documentation does not contain the fact. "
        "Each required fact is a short string that appears inside a quote."
    )
    user = (
        f"seed: {seed}\ndomain: {slot.domain}\nsite: {slot.site}\nsplit: {slot.split}\n"
        f"Write these records: {quota_text}.\n\n" + "\n\n".join(blocks)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_candidate(raw: dict[str, Any], slot: Slot) -> dict[str, Any]:
    question_type = raw["question_type"]
    question = str(raw.get("question", "")).strip()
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
    if cache_path.is_file():
        content = json.loads(cache_path.read_text(encoding="utf-8"))["content"]
    else:
        content = client.complete(_messages(slot, pages, seed, quotas))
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
