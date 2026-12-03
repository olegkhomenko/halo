"""Quote failures, cross-split removal, and the seeded inspection sample."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.schema import record_id  # noqa: E402
from halo_frugal.verify import dedupe_across_splits, verify_record  # noqa: E402

QUOTE = "The default request timeout is 30 seconds for the public API."
PAGE = f"# Limits\n\n{QUOTE}\n\nThe public API guide is the source for this limit.\n"
URL = "https://docs.example.com/limits"


def _load_script(name: str):
    path = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(split: str, question: str, identifier: str | None = None) -> dict:
    return {
        "id": identifier or record_id("example", "example", question, "exact_parameter"),
        "domain": "example",
        "site": "example",
        "split": split,
        "question_type": "exact_parameter",
        "question": question,
        "answer": "30 seconds",
        "required_facts": ["30 seconds"],
        "gold_urls": [URL],
        "gold_quotes": [{"url": URL, "quote": QUOTE}],
        "is_answerable": True,
    }


class VerifyTests(unittest.TestCase):
    def test_named_quote_failure(self) -> None:
        question = "What is the documented default request timeout for this public API?"
        record = _row("train", question, "badquote1")
        record["gold_quotes"] = [
            {"url": URL, "quote": "This sentence is long enough to be a quote and is not on the page."}
        ]
        with self.assertRaises(Exception) as caught:
            verify_record(record, {URL: PAGE})
        self.assertIn("badquote1", str(caught.exception))
        script = _load_script("inspect_sample.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = root / "train.jsonl"
            rows.write_text(json.dumps(record) + "\n", encoding="utf-8")
            code = script.main(
                ["--seed", "0"],
                rows_path=rows,
                report_dir=root,
                pages_by_url={URL: PAGE},
            )
            report = (root / "inspect-0.md").read_text(encoding="utf-8")
        self.assertEqual(code, 1)
        self.assertIn("badquote1", report)
        self.assertIn("quote check: fail", report)

    def test_cross_split_removal_keeps_the_held_out_row(self) -> None:
        question = "What is the documented default request timeout for this public API?"
        train = _row("train", question, "aaaaaaaa")
        test = _row("test", question, "bbbbbbbb")
        kept, removals = dedupe_across_splits([train, test])
        self.assertEqual([row["id"] for row in kept], ["bbbbbbbb"])
        self.assertEqual(removals[0]["removed_id"], "aaaaaaaa")
        self.assertEqual(removals[0]["kept_split"], "test")
        earlier = _row("train", question, "cccccccc")
        later = _row("train", question, "dddddddd")
        kept_inside, inside = dedupe_across_splits([later, earlier])
        self.assertEqual([row["id"] for row in kept_inside], ["cccccccc"])
        self.assertEqual(inside[0]["removed_id"], "dddddddd")

    def test_inspection_sample_is_one_hundred_rows(self) -> None:
        records = []
        for index in range(120):
            question = (
                f"What is the documented default request timeout for unique token alpha{index:05d} "
                "in this public API guide?"
            )
            records.append(_row("train", question))
        script = _load_script("inspect_sample.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = root / "train.jsonl"
            rows.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            code = script.main(
                ["--seed", "0", "--n", "100"],
                rows_path=rows,
                report_dir=root,
                pages_by_url={URL: PAGE},
            )
            report = (root / "inspect-0.md").read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertIn("Sampled: 100", report)
        self.assertIn("Train rows: 120", report)
        self.assertIn("quote check: pass", report)
        self.assertIn("gold_quotes", report)
        self.assertEqual(report.count("\n## "), 100)


if __name__ == "__main__":
    unittest.main()
