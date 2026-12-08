"""Checks release assembly preserves accepted sources and protected comparisons."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_frugal.finalize import QuestionSet, select_site, write_release  # noqa: E402


class FinalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.url = "https://docs.example.org/usage"
        self.quote = "The example configuration sets the timeout to thirty seconds by default."
        self.pages = {self.url: self.quote}

    def question(self, key: str, question: str, *, site: str = "example") -> dict:
        return {
            "id": f"record-{key}",
            "site": site,
            "domain": "example",
            "split": "val",
            "question_type": "exact_parameter",
            "question": question,
            "answer": "thirty seconds",
            "is_answerable": True,
            "required_facts": ["thirty seconds"],
            "gold_urls": [self.url],
            "gold_quotes": [{"url": self.url, "quote": self.quote}],
        }

    def test_protected_collision_is_removed_before_quota_gate(self) -> None:
        prior = self.question("old", "What timeout is documented?")
        prior["split"] = "train"
        before = prior.copy()
        duplicate = self.question("new", "What timeout is documented?")
        selected, counts, overlaps = select_site(
            [duplicate], self.pages, QuestionSet([prior]), {"exact_parameter": 1}
        )
        self.assertEqual(selected, [])
        self.assertEqual(counts, {"exact_parameter": 0})
        self.assertEqual(overlaps[0]["kept_id"], "record-old")
        self.assertEqual(prior, before)

    def test_invalid_quote_stops_assembly(self) -> None:
        row = self.question("bad", "What timeout is documented?")
        row["gold_quotes"][0]["quote"] = self.quote + " Added words."
        with self.assertRaisesRegex(ValueError, "bad"):
            select_site([row], self.pages, QuestionSet([]), {"exact_parameter": 1})

    def test_release_is_idempotent_and_refuses_to_replace_a_changed_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "release"
            payload = b'{"id":"sample"}\n'
            rows = {"val": []}
            documents = {"val": [{"url": self.url, "markdown": self.quote}]}
            kwargs = {
                "destination": destination,
                "profile": "validation-draft",
                "rows": rows,
                "documents": documents,
                "inputs": {"val.jsonl": payload},
                "inventory": [],
                "rejections": [],
            }
            first = write_release(**kwargs)
            self.assertEqual(first, write_release(**kwargs))
            path = destination / "val.jsonl"
            path.write_text("external change", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_release(**kwargs)
            self.assertEqual(path.read_text(encoding="utf-8"), "external change")


if __name__ == "__main__":
    unittest.main()
