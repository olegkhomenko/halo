"""Parsing of instruct generations. These tests do not load a checkpoint."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.checkpoint_completer import (  # noqa: E402
    adapter_base_id,
    generated_text,
    parse_generation,
    resolve_template_messages,
)


class ParseGenerationTests(unittest.TestCase):
    def test_terminal_tokens_are_removed_without_losing_tool_delimiters(self) -> None:
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def decode(self, ids, *, skip_special_tokens):
                self_ids = {2: "<tool_call>", 3: "30 seconds", 4: "</tool_call>"}
                assert not skip_special_tokens
                return "".join(self_ids[token] for token in ids)

        self.assertEqual(generated_text(Tokenizer(), [2, 3, 4, 9, 1, 0], [1, 9]),
                         "<tool_call>30 seconds</tool_call>")

    def test_tool_call_block_parses(self) -> None:
        text = '<tool_call>\n{"name": "search_docs", "arguments": {"query": "timeout", "k": 3}}\n</tool_call>'
        content, calls = parse_generation(text)
        self.assertEqual(content, "")
        self.assertEqual(calls[0].name, "search_docs")
        self.assertTrue(calls[0].parsed)
        self.assertEqual(calls[0].arguments, {"query": "timeout", "k": 3})

    def test_broken_tool_block_is_malformed(self) -> None:
        _content, calls = parse_generation("<tool_call>not json</tool_call>")
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0].parsed)

    def test_plain_answer_is_not_a_tool(self) -> None:
        content, calls = parse_generation("The documentation does not contain the fact.")
        self.assertEqual(calls, [])
        self.assertIn("does not contain", content)

    def test_think_block_is_removed(self) -> None:
        content, calls = parse_generation("<think>hidden</think>The documentation does not contain the fact.")
        self.assertEqual(calls, [])
        self.assertNotIn("hidden", content)

    def test_bare_json_tool_parses(self) -> None:
        text = '{"tool": "open_page", "arguments": {"url": "https://docs.example.com/a"}}'
        _content, calls = parse_generation(text)
        self.assertEqual(calls[0].name, "open_page")
        self.assertTrue(calls[0].parsed)

    def test_tool_result_becomes_a_user_message(self) -> None:
        rendered = resolve_template_messages(
            [{"role": "system", "content": "Look up the docs."}, {"role": "tool", "content": "[]"}]
        )
        self.assertEqual(rendered[0]["role"], "system")
        self.assertEqual(rendered[1]["role"], "user")
        self.assertIn("[]", rendered[1]["content"])

    def test_adapter_directory_names_its_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507"}),
                encoding="utf-8",
            )
            self.assertEqual(adapter_base_id(str(root)), "Qwen/Qwen3-4B-Instruct-2507")
            self.assertIsNone(adapter_base_id(str(root / "missing")))

    def test_ministral3_native_tool_calls_parse_single_and_parallel(self) -> None:
        single = '[TOOL_CALLS]search_docs[ARGS]{"query": "timeout setting", "k": 5}'
        content, calls = parse_generation(single)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "search_docs")
        self.assertEqual(calls[0].arguments, {"query": "timeout setting", "k": 5})

        parallel = (
            '[TOOL_CALLS]open_page[ARGS]{"url": "https://docs.example.com/a"}'
            '[TOOL_CALLS]open_page[ARGS]{"url": "https://docs.example.com/b", "offset": 2000}'
        )
        content, calls = parse_generation(parallel)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].arguments["url"], "https://docs.example.com/a")
        self.assertEqual(calls[1].arguments, {"url": "https://docs.example.com/b", "offset": 2000})


if __name__ == "__main__":
    unittest.main()
