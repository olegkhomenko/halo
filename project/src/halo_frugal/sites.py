"""Matrix load, pilot selection, and the backup-slot rule."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[3]
SITES_PATH = REPO_ROOT / "project" / "sites.json"
RAW_ROOT = REPO_ROOT / "project" / "raw_crawl"
ARTIFACTS_ROOT = REPO_ROOT / "project" / "artifacts"


@dataclass(frozen=True)
class Slot:
    domain: str
    site: str
    split: str
    root_url: str
    backup_url: str | None
    page_limit: int
    include_prefixes: tuple[str, ...]
    extra_exclude_segments: tuple[str, ...]

    @property
    def host(self) -> str:
        return urlsplit(self.root_url).netloc.lower()


@dataclass(frozen=True)
class Matrix:
    exclude_segments: tuple[str, ...]
    matrix_cap_credits: int
    budget_credits: int
    min_kept_pages: int
    hard_page_cap: int
    pilot_sites: tuple[str, ...]
    pilot_page_limit: int
    pilot_rows: int
    pilot_quotas: dict[str, int]
    live_search_credits: int
    gate_sites: tuple[str, ...]
    gate_page_limit: int
    gate_rows: int
    gate_quotas: dict[str, int]
    slots: tuple[Slot, ...]

    def slot_by_site(self, site: str) -> Slot:
        for slot in self.slots:
            if slot.site == site:
                return slot
        raise KeyError(f"unknown site {site}")

    def pilot_slots(self) -> tuple[Slot, ...]:
        return tuple(self.slot_by_site(site) for site in self.pilot_sites)

    def gate_slots(self) -> tuple[Slot, ...]:
        return tuple(self.slot_by_site(site) for site in self.gate_sites)

    def select(self, site_ids: list[str] | None, *, pilot: bool) -> tuple[Slot, ...]:
        if pilot:
            return self.pilot_slots()
        if not site_ids:
            return self.slots
        return tuple(self.slot_by_site(site) for site in site_ids)


def _require_https(url: str, label: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        raise ValueError(f"{label} must be an absolute https URL, got {url}")
    return url


def load_matrix(path: Path | None = None) -> Matrix:
    source = path or SITES_PATH
    data = json.loads(source.read_text(encoding="utf-8"))
    hard_cap = int(data["hard_page_cap"])
    seen: set[str] = set()
    slots: list[Slot] = []
    for raw in data["slots"]:
        site = raw["site"]
        if site in seen:
            raise ValueError(f"duplicate site id {site}")
        seen.add(site)
        if raw["split"] not in ("train", "val", "test"):
            raise ValueError(f"{site} split must be train, val, or test")
        page_limit = int(raw["page_limit"])
        if page_limit < 1 or page_limit > hard_cap:
            raise ValueError(f"{site} page_limit {page_limit} is outside 1..{hard_cap}")
        backup = raw.get("backup_url")
        slots.append(
            Slot(
                domain=raw["domain"],
                site=site,
                split=raw["split"],
                root_url=_require_https(raw["root_url"], site),
                backup_url=_require_https(backup, f"{site} backup") if backup else None,
                page_limit=page_limit,
                include_prefixes=tuple(raw.get("include_prefixes") or ()),
                extra_exclude_segments=tuple(raw.get("extra_exclude_segments") or ()),
            )
        )
    pilot_sites = tuple(data["pilot_sites"])
    if pilot_sites != ("vllm", "stripe", "duckdb"):
        raise ValueError("pilot_sites must be vllm, stripe, duckdb")
    for site in pilot_sites:
        if site not in seen:
            raise ValueError(f"pilot site {site} is not in the matrix")
    quotas = {key: int(value) for key, value in data["pilot_quotas"].items()}
    if sum(quotas.values()) != int(data["pilot_rows"]):
        raise ValueError("pilot quotas must sum to pilot_rows")
    gate_sites = tuple(data["gate_sites"])
    if len(gate_sites) < 2:
        raise ValueError("the model gate needs at least two test sites")
    gate_domains = set()
    slots_by_site = {item.site: item for item in slots}
    for site in gate_sites:
        slot = slots_by_site.get(site)
        if slot is None:
            raise ValueError(f"gate site {site} is not in the matrix")
        if slot.split != "test":
            raise ValueError(f"gate site {site} must be a test slot")
        gate_domains.add(slot.domain)
    if len(gate_domains) < 2:
        raise ValueError("gate sites must come from different domains")
    gate_page_limit = int(data["gate_page_limit"])
    if gate_page_limit != 20:
        raise ValueError("the model-gate page cap is 20")
    gate_quotas = {key: int(value) for key, value in data["gate_quotas"].items()}
    expected_gate = {"exact_parameter": 7, "multi_hop": 6, "troubleshooting": 5, "abstention": 2}
    if gate_quotas != expected_gate:
        raise ValueError("gate quotas must be 7 exact, 6 multi_hop, 5 troubleshooting, and 2 abstention")
    gate_rows = int(data["gate_rows"])
    if gate_rows != 20 or sum(gate_quotas.values()) != gate_rows:
        raise ValueError("gate quotas must sum to 20 rows")
    if len(slots) != 28:
        raise ValueError(f"the matrix has {len(slots)} slots, expected 28")
    domains = {slot.domain for slot in slots}
    if len(domains) != 7:
        raise ValueError(f"the matrix has {len(domains)} domains, expected 7")
    return Matrix(
        exclude_segments=tuple(data["exclude_segments"]),
        matrix_cap_credits=int(data["matrix_cap_credits"]),
        budget_credits=int(data["budget_credits"]),
        min_kept_pages=int(data["min_kept_pages"]),
        hard_page_cap=hard_cap,
        pilot_sites=pilot_sites,
        pilot_page_limit=int(data["pilot_page_limit"]),
        pilot_rows=int(data["pilot_rows"]),
        pilot_quotas=quotas,
        live_search_credits=int(data["live_search_credits"]),
        gate_sites=gate_sites,
        gate_page_limit=gate_page_limit,
        gate_rows=gate_rows,
        gate_quotas=gate_quotas,
        slots=tuple(slots),
    )


def storage_dir(raw_root: Path, slot: Slot, *, backup: bool) -> Path:
    name = f"{slot.site}__backup" if backup else slot.site
    return raw_root / slot.domain / name
