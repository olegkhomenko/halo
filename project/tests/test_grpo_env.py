"""Offline docs environment, launch commands, and config keys. No Halo and no network."""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.grpo_env import DocsToolEnvironment  # noqa: E402
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.launch import hf_jobs, recipe_for, vllm_argv  # noqa: E402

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


def _top_keys(path: Path) -> list[str]:
    keys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        code = line.split("#", 1)[0]
        if not code.strip() or code[0] in " \t-":
            continue
        if ":" in code:
            keys.append(code.split(":", 1)[0].strip())
    return keys


class EnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.index = Path(self.tmp.name) / "index"
        build_index([{"url": URL, "markdown": PAGE}], self.index)
        self.env = DocsToolEnvironment(self.index, max_turns=4)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_search_then_open_then_answer(self) -> None:
        state = self.env.reset("What is the documented default request timeout?")
        state = self.env.step(
            state,
            json.dumps({"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}}),
            tokens=4,
        )
        self.assertFalse(state.done)
        self.assertEqual(state.tool_calls, 1)
        self.assertEqual(state.malformed_calls, 0)
        state = self.env.step(
            state,
            json.dumps({"tool": "open_page", "arguments": {"url": URL}}),
            tokens=4,
        )
        self.assertEqual(state.opened_urls, [URL])
        state = self.env.step(state, "30 seconds", tokens=6)
        self.assertTrue(state.done)
        self.assertFalse(state.truncated)
        self.assertEqual(state.answer, "30 seconds")
        self.assertEqual(state.total_tokens, 14)
        self.assertEqual(state.tool_calls, 2)
        output = state.as_output()
        self.assertEqual(output["cited_urls"], [URL])

    def test_malformed_json_counts_and_continues(self) -> None:
        state = self.env.reset("What is the documented default request timeout?")
        state = self.env.step(state, "{not json", tokens=2)
        self.assertEqual(state.tool_calls, 1)
        self.assertEqual(state.malformed_calls, 1)
        self.assertFalse(state.done)
        self.assertEqual(state.messages[-1]["content"], "malformed tool call")

    def test_unknown_tool_is_malformed(self) -> None:
        state = self.env.reset("What is the documented default request timeout?")
        state = self.env.step(state, json.dumps({"tool": "browse", "arguments": {}}), tokens=1)
        self.assertEqual(state.malformed_calls, 1)
        self.assertEqual(state.tool_calls, 1)
        self.assertFalse(state.done)

    def test_missing_page_is_not_malformed(self) -> None:
        state = self.env.reset("What is the documented default request timeout?")
        state = self.env.step(
            state,
            "",
            [{"function": {"name": "open_page", "arguments": json.dumps({"url": "https://missing.example/nope"})}}],
            tokens=3,
        )
        self.assertEqual(state.malformed_calls, 0)
        self.assertEqual(state.opened_urls, [])
        self.assertIn("not in the index", state.messages[-1]["content"])

    def test_search_is_deterministic_across_resets(self) -> None:
        first = self.env.reset("timeout")
        first = self.env.step(first, json.dumps({"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}}))
        second = self.env.reset("timeout")
        second = self.env.step(second, json.dumps({"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}}))
        self.assertEqual(first.messages[-1]["content"], second.messages[-1]["content"])

    def test_plain_text_ends_the_episode(self) -> None:
        state = self.env.reset("What is the documented default request timeout?")
        state = self.env.step(state, "30 seconds", tokens=5)
        self.assertTrue(state.done)
        self.assertEqual(state.answer, "30 seconds")
        self.assertEqual(state.tool_calls, 0)

    def test_system_prompt_matches_eval_and_parses_parallel_tool_blocks_with_offset(self) -> None:
        from halo_frugal.eval_agent import SYSTEM_PROMPT as EVAL_SYSTEM_PROMPT

        state = self.env.reset("What is the documented default request timeout?")
        self.assertEqual(state.messages[0]["content"], EVAL_SYSTEM_PROMPT)
        parallel = (
            '<tool_call>\n{"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}}\n</tool_call>\n'
            f'<tool_call>\n{{"tool": "open_page", "arguments": {{"url": "{URL}", "offset": 0}}}}\n</tool_call>'
        )
        state = self.env.step(state, parallel, tokens=12)
        self.assertFalse(state.done)
        self.assertEqual(state.tool_calls, 2)
        self.assertEqual(state.malformed_calls, 0)
        self.assertEqual(state.opened_urls, [URL])
        self.assertEqual(len(state.observations), 1)
        self.assertEqual(state.observations[0]["url"], URL)
        self.assertEqual(state.observations[0]["start"], 0)
        self.assertIn(QUOTE, state.observations[0]["text"])

    def test_tool_turn_at_max_turns_truncates_with_empty_answer(self) -> None:
        env = DocsToolEnvironment(self.index, max_turns=1)
        state = env.reset("What is the documented default request timeout?")
        state = env.step(state, json.dumps({"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}}))
        self.assertTrue(state.done)
        self.assertTrue(state.truncated)
        self.assertEqual(state.answer, "")

    def test_rollout_does_not_open_a_socket(self) -> None:
        def boom(*_args, **_kwargs):
            raise AssertionError("rollout opened a socket")

        original = socket.socket
        socket.socket = boom  # type: ignore[assignment]
        try:
            state = self.env.reset("timeout")
            state = self.env.step(
                state, json.dumps({"tool": "search_docs", "arguments": {"query": "timeout", "k": 1}})
            )
            self.env.step(state, json.dumps({"tool": "open_page", "arguments": {"url": URL}}))
        finally:
            socket.socket = original

    def test_import_does_not_import_halo(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT / 'project' / 'src')!r})\n"
            "import halo_frugal.grpo_env as env\n"
            "assert 'halo' not in sys.modules, sorted(sys.modules)\n"
            "try:\n"
            "    env.ensure_halo_environment()\n"
            "except Exception:\n"
            "    # The host interpreter is not the Halo image. Halo's package init\n"
            "    # raises AttributeError against this transformers build, which is\n"
            "    # the expected outcome. Importing grpo_env itself must stay lazy.\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit('halo imported')\n"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class WarmupTests(unittest.TestCase):
    def test_warmup_writes_search_and_answer(self) -> None:
        script = _load_script("prepare_sft_warmup.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index"
            build_index([{"url": URL, "markdown": PAGE}], index)
            rows = [
                {
                    "question": "What is the documented default request timeout for this public API?",
                    "answer": "30 seconds",
                    "is_answerable": True,
                    "gold_urls": [URL],
                }
            ]
            destination = root / "sft_warmup.jsonl"
            count = script.write_warmup(rows, index, destination)
            self.assertEqual(count, 1)
            record = json.loads(destination.read_text(encoding="utf-8"))
            roles = [message["role"] for message in record["messages"]]
            self.assertEqual(roles[0], "system")
            self.assertIn("<tool_call>", json.dumps(record["messages"]))
            self.assertIn("search_docs", json.dumps(record["messages"]))
            self.assertIn("Tool result:", json.dumps(record["messages"]))
            self.assertEqual(record["messages"][-1]["content"], "30 seconds")
            self.assertEqual(record["tools"][0]["function"]["name"], "search_docs")


class LaunchTests(unittest.TestCase):
    def test_configs_use_declared_keys(self) -> None:
        qwen = _top_keys(ROOT / "project" / "configs" / "grpo-qwen3-4b.yaml")
        qwen35 = _top_keys(ROOT / "project" / "configs" / "grpo-qwen3.5-4b.yaml")
        for keys in (qwen, qwen35):
            self.assertIn("environment_type", keys)
            self.assertNotIn("max_completion_length", keys)
            self.assertNotIn("system_prompt", keys)
            self.assertNotIn("expert_parallel_size", keys)
            self.assertNotIn("tensor_parallel_size", keys)
        self.assertNotIn("rollout_thinking", qwen)
        self.assertIn("rollout_thinking", qwen35)
        sft = (ROOT / "project" / "configs" / "sft-qwen3-4b.yaml").read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3-4B-Instruct-2507", sft)
        self.assertIn("project/artifacts/dataset/sft_warmup.jsonl", sft)
        sft35 = (ROOT / "project" / "configs" / "sft-qwen3.5-4b.yaml").read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3.5-4B", sft35)
        self.assertNotIn("expert_parallel_size:", sft35)

    def test_hf_commands_match_the_server_contract(self) -> None:
        qwen = recipe_for("qwen3-4b")
        jobs = hf_jobs(qwen, stage="full", gpu="H200", bucket="example/halo-frugal", no_white_circle=True)
        text = "\n".join(" ".join(command) for command in jobs)
        self.assertIn("project/configs/sft-qwen3-4b.yaml", text)
        self.assertIn("project/configs/grpo-qwen3-4b.yaml", text)
        self.assertIn("--report_to=none", text)
        self.assertIn("--no-white-circle", text)
        self.assertIn("--tool-call-parser hermes", text)
        self.assertNotIn("enable-return-routed-experts", text)
        self.assertIn("vllm-0.32.0-1.3.0", text)
        self.assertIn("hopper-1.3.0", text)
        self.assertNotIn("--detach", jobs[0])
        serve = vllm_argv(recipe_for("qwen3.5-4b"))
        self.assertIn("qwen3_xml", serve)
        self.assertNotIn("--enable-return-routed-experts", serve)

    def test_grpo_forwards_white_circle_secrets(self) -> None:
        qwen = recipe_for("qwen3-4b")
        jobs = hf_jobs(qwen, stage="grpo", gpu="H200", bucket="example/halo-runs")
        trainer = " ".join(jobs[-1])
        self.assertIn("--secrets WHITECIRCLE_API_KEY", trainer)
        self.assertIn("--secrets WHITECIRCLE_ENVIRONMENT_ID", trainer)
        self.assertNotIn("WHITECIRCLE", " ".join(jobs[0]))

    def test_shell_script_parses(self) -> None:
        script = ROOT / "project" / "scripts" / "run_hf_job.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)

    def test_modal_print_smoke_has_no_modal_import(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "project" / "scripts" / "run_modal_train.py"), "--print", "smoke"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("smoke-qwen3-4b.yaml", completed.stdout)
        self.assertIn("--report_to=none", completed.stdout)
        source = (ROOT / "project" / "scripts" / "run_modal_train.py").read_text(encoding="utf-8")
        self.assertIn(".entrypoint([])", source)
        self.assertIn("version=2", source)
        self.assertIn("add_local_dir", source)
        self.assertIn("python scripts/training/sft.py", completed.stdout)
        self.assertNotIn("pip install vllm", source)

    def test_ministral_grpo_v2_config_has_expected_ablation_knobs(self) -> None:
        v2 = (ROOT / "project" / "configs" / "grpo-ministral3-8b-v2.yaml").read_text(encoding="utf-8")
        self.assertIn("beta: 0.04", v2)
        self.assertIn("learning_rate: 6.0e-06", v2)
        self.assertIn("token_budget: 190", v2)
        self.assertIn("multihop_call_budget: 3", v2)
        self.assertIn("exempt_offset_calls: true", v2)
        self.assertIn("use_liger_kernel: false", v2)


if __name__ == "__main__":
    unittest.main()
