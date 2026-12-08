"""Collector tests. The transport never leaves the process."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import CreditCapError, SlotBlocked, collect_matrix, save_manifest  # noqa: E402
from halo_frugal.firecrawl_client import FirecrawlClient  # noqa: E402
from halo_frugal.schema import empty_manifest  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "docs_page.md"
SECRET = "super-secret-firecrawl"


def _load_script(name: str):
    script = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _body(number: int) -> str:
    base = FIXTURE.read_text(encoding="utf-8")
    return base + f"\nThe public guide for item {number} is the source of this page.\n"


class FakeTransport:
    def __init__(self, maps: dict[str, list[str]], scrapes: dict[str, dict]) -> None:
        self.maps = maps
        self.scrapes = scrapes
        self.calls: list[tuple[str, str]] = []

    def __call__(self, url: str, body: dict, headers: dict) -> tuple[int, dict]:
        assert headers["Authorization"] == f"Bearer {SECRET}"
        self.calls.append((url, body["url"]))
        if url.endswith("/v2/map"):
            return 200, {"success": True, "links": self.maps[body["url"]]}
        if url.endswith("/v2/scrape"):
            page = self.scrapes[body["url"]]
            return 200, {
                "success": True,
                "data": {
                    "markdown": page["markdown"],
                    "metadata": {"statusCode": page["status"]},
                },
            }
        raise AssertionError(url)


class CollectTests(unittest.TestCase):
    def test_finalization_scope_aliases_and_resume(self) -> None:
        matrix = replace(load_matrix(), min_kept_pages=2)
        slot = matrix.slot_by_site("ruff")
        root = slot.root_url
        good = [root + "/guide", root + "/only.md"]
        links = [root + "/guide.md", root + "/404", root + "/_next/image", root + "ed/other",
                 root.replace("/ruff", "/uv/guide"), *good]
        transport = FakeTransport(
            {root: links}, {url: {"status": 200, "markdown": _body(i)} for i, url in enumerate(good)},
        )
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            result = collect_matrix((slot,), matrix, raw, client, pilot=False, finalization=True, page_limit=2)
            self.assertEqual([url for path, url in transport.calls if path.endswith("scrape")], good)
            self.assertEqual(result["sites"][0]["eligible_unique_pages"], 2)
            self.assertEqual(result["sites"][0]["newly_saved_pages"], 2)
            again = collect_matrix((slot,), matrix, raw, None, pilot=False, finalization=True, page_limit=2)
            self.assertEqual(again["sites"][0]["newly_saved_pages"], 0)
            self.assertEqual(again["spent_credits"], result["spent_credits"])

    def test_finalization_thin_primary_records_shortfall_without_backup(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("pydantic")
        url = slot.root_url + "guide"
        transport = FakeTransport({slot.root_url: [url]}, {url: {"status": 400, "markdown": _body(0)}})
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_matrix((slot,), matrix, Path(tmp), client, pilot=False, finalization=True, page_limit=40)
            self.assertEqual(len(transport.calls), 2)
            self.assertFalse(result["sites"][0]["active"])
            self.assertEqual(result["sites"][0]["eligible_unique_pages"], 0)

    def test_matrix_has_pilot_sites(self) -> None:
        matrix = load_matrix()
        self.assertEqual(matrix.pilot_sites, ("vllm", "stripe", "duckdb"))
        self.assertEqual(len(matrix.slots), 28)
        self.assertEqual(matrix.slot_by_site("ollama").root_url, "https://docs.ollama.com")
        self.assertEqual(matrix.min_kept_pages, 30)
        self.assertEqual(matrix.matrix_cap_credits, 3400)

    def test_path_filter_resume_and_structure(self) -> None:
        matrix = replace(load_matrix(), min_kept_pages=1)
        slot = matrix.slot_by_site("vllm")
        good = [
            "https://docs.vllm.ai/usage/limits",
            "https://docs.vllm.ai/usage/errors",
        ]
        links = [
            "https://docs.vllm.ai/changelog/v1",
            "https://docs.vllm.ai/blog/hello",
            "https://docs.vllm.ai/guide.pdf",
            "https://docs.vllm.ai/logo.png",
            "https://example.com/docs/nope",
            *good,
        ]
        scrapes = {url: {"status": 200, "markdown": _body(index)} for index, url in enumerate(good, start=1)}
        transport = FakeTransport({slot.root_url: links}, scrapes)
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            manifest = collect_matrix((slot,), matrix, raw, client, pilot=True, page_limit=40)
            scraped = [url for path, url in transport.calls if path.endswith("/v2/scrape")]
            self.assertEqual(scraped, sorted(good))
            self.assertEqual(manifest["spent_credits"], 1 + len(good))
            entry = manifest["sites"][0]
            self.assertEqual(entry["paths_skipped"], 5)
            self.assertGreaterEqual(entry["pages_kept"], 2)
            saved = (raw / "llm-inference" / "vllm" / "pages.json").read_text(encoding="utf-8")
            self.assertNotIn(SECRET, saved)
            self.assertIn("# Limits", saved)
            self.assertIn("timeout = 30", saved)
            self.assertIn("| timeout | 30 |", saved)
            self.assertIn("--enable-batch", saved)
            self.assertNotIn("Skip to content", saved)
            calls_after_first = len(transport.calls)
            again = collect_matrix((slot,), matrix, raw, client, pilot=True, page_limit=40)
            self.assertEqual(len(transport.calls), calls_after_first)
            self.assertEqual(again["sites"][0]["resume_count"], 1)
            self.assertEqual(again["spent_credits"], manifest["spent_credits"])

    def test_credit_cap_refuses_before_the_request(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("stripe")

        def explode(url: str, body: dict, headers: dict) -> tuple[int, dict]:
            raise AssertionError(f"request sent to {url}")

        client = FirecrawlClient(SECRET, transport=explode, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            manifest = empty_manifest(matrix.budget_credits, matrix.matrix_cap_credits)
            manifest["spent_credits"] = 3400
            save_manifest(raw, manifest)
            with self.assertRaises(CreditCapError):
                collect_matrix((slot,), matrix, raw, client, pilot=False, page_limit=40)

    def test_backup_replaces_a_thin_primary(self) -> None:
        matrix = replace(load_matrix(), min_kept_pages=3)
        slot = replace(matrix.slot_by_site("vllm"), backup_url="https://backup.example.com/docs")
        primary = [f"https://docs.vllm.ai/usage/page-{index}" for index in range(2)]
        backup = [f"https://backup.example.com/docs/page-{index}" for index in range(3)]
        scrapes = {
            url: {"status": 200, "markdown": _body(100 + index)}
            for index, url in enumerate(primary + backup)
        }
        transport = FakeTransport(
            {slot.root_url: primary, slot.backup_url: backup},
            scrapes,
        )
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            manifest = collect_matrix((slot,), matrix, raw, client, pilot=False, page_limit=40)
            active = [entry for entry in manifest["sites"] if entry["active"]]
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["role"], "backup")
            self.assertTrue(active[0]["storage"].endswith("__backup"))
            self.assertGreaterEqual(active[0]["pages_kept"], 3)

    def test_page_limit_flag_caps_scrapes(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("modal")
        self.assertEqual(slot.page_limit, 110)
        links = [f"https://modal.com/docs/guide/page-{index:02d}" for index in range(45)]
        scrapes = {url: {"status": 200, "markdown": _body(index)} for index, url in enumerate(links)}
        transport = FakeTransport({slot.root_url: links}, scrapes)
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        crawl = _load_script("crawl_matrix.py")
        with tempfile.TemporaryDirectory() as tmp:
            code = crawl.main(
                ["--sites", "modal", "--page-limit", "40"],
                client=client,
                raw_root=Path(tmp),
            )
        self.assertEqual(code, 0)
        scraped = [url for path, url in transport.calls if path.endswith("/v2/scrape")]
        self.assertEqual(len(scraped), 40)
        refused = crawl.main(["--sites", "modal", "--page-limit", "0"], client=client, raw_root=Path(tmp))
        self.assertEqual(refused, 1)
        self.assertEqual(len(scraped), 40)

    def test_thin_slot_without_backup_is_blocked(self) -> None:
        matrix = replace(load_matrix(), min_kept_pages=3)
        slot = matrix.slot_by_site("duckdb")
        links = ["https://duckdb.org/docs/guide"]
        scrapes = {links[0]: {"status": 200, "markdown": _body(7)}}
        transport = FakeTransport({slot.root_url: links}, scrapes)
        client = FirecrawlClient(SECRET, transport=transport, sleeper=lambda _seconds: None)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SlotBlocked):
            collect_matrix((slot,), matrix, Path(tmp), client, pilot=False, page_limit=40)


if __name__ == "__main__":
    unittest.main()
