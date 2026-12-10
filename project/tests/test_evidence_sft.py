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

    def test_abstention_opens_plausible_same_site_page_before_refusing(self) -> None:
        row = {**self.record, "site": "example", "is_answerable": False,
               "question": 'What is the "public API retry limit"?',
               "question_type": "abstention", "answer": "Unsupported.", "gold_quotes": []}
        trace = prepare_evidence_sft.build_trace(row, self.index)
        self.assertEqual(trace["messages"][-1]["content"], "The supplied documentation does not contain that information.")
        self.assertEqual(sum("<tool_call>" in message["content"] for message in trace["messages"]), 2)
        open_call = json.loads(trace["messages"][4]["content"].splitlines()[1])
        self.assertEqual(open_call, {"tool": "open_page", "arguments": {"url": URL}})

    def test_multi_hop_opens_both_pages_in_parallel(self) -> None:
        url2 = "https://docs.example.com/retries"
        quote2 = "Failed requests retry at most 3 times."
        index = self.root / "index/multi"
        build_index(
            [
                {"url": URL, "markdown": f"# Timeouts\n\n{QUOTE}\n"},
                {"url": url2, "markdown": f"# Retries\n\n{quote2}\n"},
            ],
            index,
        )
        row = {
            **self.record,
            "question_type": "multi_hop",
            "question": "What is the public API timeout and how many times do failed requests retry?",
            "answer": "Timeout is 30 seconds and retries are 3.",
            "gold_quotes": [{"url": URL, "quote": QUOTE}, {"url": url2, "quote": quote2}],
        }
        trace = prepare_evidence_sft.build_trace(row, index)
        assistant_turns = [m["content"] for m in trace["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(assistant_turns), 3)
        self.assertEqual(assistant_turns[1].count("<tool_call>"), 2)
        self.assertEqual(assistant_turns[2], f"{row['answer']}\nSources: {URL} {url2}")

    def test_missing_default_window_recovers_with_offset(self) -> None:
        head = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda " * 5
        filler = ("unrelated padding text line for spacing purposes only\n" * 60)
        deep_quote = "Special override value is Z99-ALPHA."
        index = self.root / "index/long"
        build_index([{"url": URL, "markdown": f"# Guide\n\n{head}\n\n{filler}\n\n{deep_quote}\n"}], index)
        row = {
            **self.record,
            "question": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda override value?",
            "answer": "Z99-ALPHA",
            "gold_quotes": [{"url": URL, "quote": deep_quote}],
        }
        trace = prepare_evidence_sft.build_trace(row, index)
        assistant_turns = [m["content"] for m in trace["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(assistant_turns), 4)
        offset_call = json.loads(assistant_turns[2].splitlines()[1])
        self.assertEqual(offset_call["tool"], "open_page")
        self.assertEqual(offset_call["arguments"]["url"], URL)
        self.assertIn("offset", offset_call["arguments"])
        self.assertGreater(offset_call["arguments"]["offset"], 0)
        self.assertEqual(assistant_turns[3], f"Z99-ALPHA\nSources: {URL}")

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

    def test_verbatim_evidence_includes_missing_backticked_facts_for_troubleshooting(self) -> None:
        row = {
            **self.record,
            "question_type": "troubleshooting",
            "answer": "Set the timeout option to 30 seconds.",
            "required_facts": ["default timeout of 30 seconds"],
            "gold_quotes": [{"url": URL, "quote": QUOTE}],
        }
        trace = prepare_evidence_sft.build_trace(row, self.index, verbatim_evidence=True)
        final_answer = trace["messages"][-1]["content"]
        self.assertIn(f"Evidence:\n- {QUOTE}", final_answer)
        self.assertIn(f"Sources: {URL}", final_answer)
        # exact_parameter stays concise without Evidence block
        exact_trace = prepare_evidence_sft.build_trace(self.record, self.index, verbatim_evidence=True)
        self.assertNotIn("Evidence:", exact_trace["messages"][-1]["content"])

    def test_keyword_reformulation_extracts_technical_terms_and_verifies_abstention(self) -> None:
        queries = prepare_evidence_sft._extract_keyword_queries(
            'How does `stopWhen` work with `--max-steps` in Convex?',
            site="convex",
        )
        self.assertTrue(any("stopWhen" in q and "--max-steps" in q for q in queries))
        row = {
            **self.record,
            "id": "00abcdef1234",
            "question_type": "abstention",
            "question": 'What is the "minimum supported Windows version" for `qcloud`?',
            "is_answerable": False,
            "gold_quotes": [],
            "gold_urls": [],
            "required_facts": [],
        }
        trace = prepare_evidence_sft.build_trace(row, self.index, keyword_reformulation=True)
        assistant_turns = [m["content"] for m in trace["messages"] if m["role"] == "assistant"]
        search_calls = sum(turn.count('"tool": "search_docs"') for turn in assistant_turns)
        self.assertGreaterEqual(search_calls, 2)
        self.assertIn("does not contain", assistant_turns[-1].lower())

    def test_verify_tokenization_accepts_empty_tools_for_general_replay(self) -> None:
        class FakeTokenizer:
            def __init__(self) -> None:
                self.seen_tools: list[object] = []

            def apply_chat_template(self, messages, tools=None, tokenize=False):
                self.seen_tools.append(tools)
                return "".join(f"<|im_start|>{m['role']}\n{m['content']}" for m in messages)

            def __call__(self, text, add_special_tokens=False):
                return type("Enc", (), {"input_ids": text.split()})()

        tok = FakeTokenizer()
        recipe = {
            "conversation_field": "messages",
            "tools_field": "tools",
            "assistant_message_template": "<|im_start|>assistant\n",
            "max_length": 64,
        }
        rows = [
            {
                "id": "replay-1",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "2 + 2?"},
                    {"role": "assistant", "content": "4"},
                ],
                "tools": [],
            }
        ]
        longest = run_modal_evidence_sft.verify_tokenization(rows, recipe, tok)
        self.assertGreater(longest, 0)
        self.assertEqual(tok.seen_tools, [None])
