"""Hybrid order stays fixed, a missing address is an error, and live search stays off."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import LiveSearchDisabled, live_search, load_manifest, save_manifest  # noqa: E402
from halo_frugal.index_store import PageNotFoundError, build_index, open_page, search_docs  # noqa: E402
from halo_frugal.schema import empty_manifest  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402


class ExplodingSearch:
    def search(self, query: str):
        raise AssertionError(f"live search ran for {query}")


class RecordingSearch:
    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path
        self.saw_hold = False

    def search(self, query: str):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.saw_hold = bool(manifest["live_search"]) and manifest["spent_credits"] == 2
        return {"success": True, "data": [], "creditsUsed": 2}, 1, 2


class IndexTests(unittest.TestCase):
    def test_hybrid_order_is_stable_and_missing_address_raises(self) -> None:
        pages = [
            {
                "url": "https://docs.example.com/a",
                "markdown": "# Alpha\n\nSet --max-num-seqs and the flag max_num_seqs in the guide.\n",
            },
            {
                "url": "https://docs.example.com/b",
                "markdown": "# Gamma\n\nThe other page mentions max_num_seqs once.\n",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp)
            build_index(pages, index)
            self.assertTrue((index / "hybrid.json").is_file())
            first = search_docs(index, "max_num_seqs", k=2, mode="hybrid")
            second = search_docs(index, "max_num_seqs", k=2, mode="hybrid")
            self.assertEqual(first, second)
            self.assertGreaterEqual(len(first), 1)
            with self.assertRaises(PageNotFoundError):
                open_page(index, "https://docs.example.com/missing")

    def test_live_search_is_refused_while_the_flag_is_off(self) -> None:
        matrix = load_matrix()
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            manifest = empty_manifest(matrix.budget_credits, matrix.matrix_cap_credits)
            save_manifest(raw, manifest)
            loaded = load_manifest(raw, matrix)
            with self.assertRaises(LiveSearchDisabled):
                live_search(
                    manifest=loaded,
                    matrix=matrix,
                    raw_root=raw,
                    client=ExplodingSearch(),
                    query="timeout",
                    enabled=False,
                )
            stored = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["live_search"], [])
            self.assertEqual(stored["spent_credits"], 0)
            recorder = RecordingSearch(raw / "manifest.json")
            live_search(
                manifest=load_manifest(raw, matrix),
                matrix=matrix,
                raw_root=raw,
                client=recorder,
                query="timeout",
                enabled=True,
            )
            self.assertTrue(recorder.saw_hold)

    def test_sites_flag_keeps_named_train_sites(self) -> None:
        script = ROOT / "project" / "scripts" / "build_index.py"
        spec = importlib.util.spec_from_file_location("build_index_under_test", script)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            planted = {
                ("payments", "stripe"): "https://docs.stripe.com/guide",
                ("data-vector", "duckdb"): "https://duckdb.org/docs/guide",
                ("llm-inference", "vllm"): "https://docs.vllm.ai/guide",
            }
            for (domain, site), url in planted.items():
                directory = raw / domain / site
                directory.mkdir(parents=True)
                page = {
                    "url": url,
                    "domain": domain,
                    "site": site,
                    "status_code": 200,
                    "markdown": f"# {site}\n\nThe public guide is the source of this page.\n",
                    "kept": True,
                    "drop_reason": None,
                    "content_hash": "abc",
                    "fetched_at": "2026-12-07T00:00:00Z",
                }
                (directory / "pages.json").write_text(
                    json.dumps({"pages": [page]}),
                    encoding="utf-8",
                )
            pages = module.pages_for_split(raw, "train", {"stripe", "duckdb"})
            self.assertEqual(
                sorted(page["url"] for page in pages),
                ["https://docs.stripe.com/guide", "https://duckdb.org/docs/guide"],
            )


if __name__ == "__main__":
    unittest.main()
