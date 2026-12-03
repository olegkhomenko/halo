"""Export refuses a failed gate and uploads a private repo with the competition card."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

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


def _record(index: int, split: str) -> dict:
    question = (
        f"What is the documented default request timeout for unique token zeta{split}{index:05d} "
        "in this public API guide today?"
    )
    return {
        "id": f"{split}{index:05d}abcd",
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


class ExportTests(unittest.TestCase):
    def test_failed_gate_uploads_nothing(self) -> None:
        script = _load_script("export_dataset.py")
        called = {"n": 0}

        def uploader(**kwargs):
            del kwargs
            called["n"] += 1

        with tempfile.TemporaryDirectory() as tmp:
            code = script.main(
                ["--repo", "example/halo-frugal-docs"],
                artifacts_root=Path(tmp),
                records_by_split={"train": [_record(0, "train")], "val": [], "test": []},
                pages_by_url={URL: PAGE},
                file_texts={"train.jsonl": "{}\n"},
                uploader=uploader,
                token="test-token",
            )
        self.assertEqual(code, 1)
        self.assertEqual(called["n"], 0)

    def test_private_upload_names_the_competition_on_the_card(self) -> None:
        script = _load_script("export_dataset.py")
        captured: dict = {}

        def uploader(**kwargs):
            captured.update(kwargs)

        records = {
            "train": [_record(index, "train") for index in range(2000)],
            "val": [_record(index, "val") for index in range(400)],
            "test": [_record(index, "test") for index in range(400)],
        }
        texts = {f"{split}.jsonl": "row\n" for split in records}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = root / "model_gate"
            gate.mkdir()
            (gate / "decision.json").write_text(
                json.dumps({"locked": True, "model": "Qwen/Qwen3-4B"}) + "\n",
                encoding="utf-8",
            )
            (root / "pilot").mkdir()
            (root / "pilot" / "vllm.jsonl").write_text("{}\n", encoding="utf-8")
            code = script.main(
                ["--repo", "example/halo-frugal-docs"],
                artifacts_root=root,
                records_by_split=records,
                pages_by_url={URL: PAGE},
                file_texts=texts,
                uploader=uploader,
                token="test-token",
            )
        self.assertEqual(code, 0)
        self.assertTrue(captured["private"])
        self.assertNotIn("pilot/vllm.jsonl", captured["files"])
        card = captured["card"]
        self.assertIn("White Circle Halo Competition", card)
        self.assertIn("example", card)
        self.assertIn("train", card)
        self.assertIn("val", card)
        self.assertIn("test", card)
        self.assertIn("gold_quotes", card)
        self.assertIn("required_facts", card)
        self.assertIn("Qwen/Qwen3-4B", card)


if __name__ == "__main__":
    unittest.main()
