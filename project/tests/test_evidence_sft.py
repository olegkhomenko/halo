"""Check that the SFT demonstrations expose the exact evidence they cite."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.index_store import build_index  # noqa: E402

from project.scripts import prepare_evidence_sft, run_modal_evidence_sft  # noqa: E402

URL = "https://docs.example.com/timeout"
QUOTE = "The public API has a default timeout of 30 seconds."


class EvidenceSftTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(scratch)
        self.index = self.root / "index/train"
        build_index([{"url": URL, "markdown": f"# Timeouts\n\n{QUOTE}\n"}], self.index)
        self.record = {"id": "train-timeout", "split": "train", "question_type": "exact_parameter",
                       "is_answerable": True, "question": "What is the public API timeout?",
                       "answer": "30 seconds", "gold_quotes": [{"url": URL, "quote": QUOTE}]}

    def test_demonstration_opens_and_cites_the_passage(self) -> None:
        trace = prepare_evidence_sft.build_trace(self.record, self.index)
        messages = trace["messages"]
        first_call = json.loads(messages[2]["content"].splitlines()[1])
        self.assertEqual(first_call["arguments"]["query"], self.record["question"])
        open_call = json.loads(messages[4]["content"].splitlines()[1])
        self.assertEqual(open_call, {"tool": "open_page", "arguments": {"url": URL}})
        passage = json.loads(messages[5]["content"].removeprefix("Tool result:\n"))
        self.assertIn(QUOTE, passage["text"])
        self.assertEqual(messages[-1]["content"], f"30 seconds\nSources: {URL}")

    def test_demonstration_rejects_missing_evidence_and_held_out_rows(self) -> None:
        missing = {**self.record, "gold_quotes": [{"url": URL, "quote": "The timeout is 45 seconds."}]}
        with self.assertRaisesRegex(prepare_evidence_sft.UnreachableEvidence, "source_passage_missing_quote"):
            prepare_evidence_sft.build_trace(missing, self.index)
        held_out = {**self.record, "split": "test"}
        with self.assertRaisesRegex(ValueError, "only training questions"):
            prepare_evidence_sft.build_trace(held_out, self.index)

    def test_abstention_target_names_no_unverified_fact(self) -> None:
        row = {**self.record, "is_answerable": False, "question": 'Where is "private_canary" defined?',
               "question_type": "abstention", "answer": "Private canary is unsupported.", "gold_quotes": []}
        trace = prepare_evidence_sft.build_trace(row, self.index)
        self.assertEqual(trace["messages"][-1]["content"], "The supplied documentation does not contain that information.")
        self.assertEqual(sum("<tool_call>" in message["content"] for message in trace["messages"]), 1)

    def test_training_reads_only_sealed_inputs_and_rejects_index_changes(self) -> None:
        rows_path = self.root / "train.jsonl"
        rows_path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
        files = {path.relative_to(self.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in [rows_path, *self.index.glob("*.json")]}
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"profile": "finalization", "base_model": prepare_evidence_sft.BASE_MODEL,
                                        "files": files, "splits": {"train": {"rows": 1}}}), encoding="utf-8")
        with patch.dict(prepare_evidence_sft.PROTECTED, {"dataset/train.jsonl": files["train.jsonl"]}):
            self.assertEqual(prepare_evidence_sft.load_training_inputs(manifest), ([self.record], self.index))
            (self.index / "documents.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training input digest mismatch"):
                prepare_evidence_sft.load_training_inputs(manifest)

    def test_training_output_starts_empty_and_retains_effective_recipe(self) -> None:
        destination = self.root / "run"
        config_text = f"output_dir: {destination}\n"

        def check_start(command, **kwargs):
            self.assertEqual(list(destination.iterdir()), [])
            config = Path(command[-1])
            self.assertNotEqual(config.parent, destination)
            self.assertEqual(config.read_text(), config_text)
            self.assertTrue(kwargs["check"])

        with patch.object(run_modal_evidence_sft.subprocess, "run", side_effect=check_start):
            saved = run_modal_evidence_sft.run_training(destination, config_text)
        self.assertEqual(saved, destination / "recipe.yaml")
        self.assertEqual(saved.read_text(), config_text)
