"""BM25 lookup stays ordered for a fixed corpus."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.index_store import PageNotFoundError, build_index, open_page, search_docs  # noqa: E402


class IndexTests(unittest.TestCase):
    def test_search_is_stable_and_open_page_returns_markdown(self) -> None:
        pages = [
            {"url": "https://docs.example.com/a", "markdown": "# Alpha\n\nalpha beta beta is the term in the guide.\n"},
            {"url": "https://docs.example.com/b", "markdown": "# Gamma\n\nalpha gamma is the other term in the guide.\n"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp)
            build_index(pages, index)
            self.assertTrue((index / "documents.json").is_file())
            self.assertTrue((index / "bm25.json").is_file())
            first = search_docs(index, "beta", k=2)
            second = search_docs(index, "beta", k=2)
            self.assertEqual(first, second)
            self.assertEqual(first[0]["url"], "https://docs.example.com/a")
            self.assertEqual(open_page(index, first[0]["url"]).splitlines()[0], "# Alpha")
            with self.assertRaises(PageNotFoundError):
                open_page(index, "https://docs.example.com/missing")
            self.assertTrue((index / "hybrid.json").is_file())
            hybrid = search_docs(index, "beta", mode="hybrid")
            self.assertEqual(hybrid, search_docs(index, "beta", mode="hybrid"))
            self.assertEqual(hybrid[0]["url"], "https://docs.example.com/a")


if __name__ == "__main__":
    unittest.main()
