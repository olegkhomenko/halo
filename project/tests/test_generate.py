"""Writer tests. The chat client is a fake transport, not a live endpoint."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.envfile import NEBIUS_BASE_URL, load_dotenv, resolve_writer_settings  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    ChatCompletionsClient,
    fit_writer_pages,
    generate_pilot,
    generate_site,
    generate_published,
    normalize_candidate,
    pages_for_writer,
    parse_records,
    refuse_published,
    verify_record,
    writer_freeze_value,
)
from halo_frugal.schema import SavedPage, content_hash, empty_manifest, utc_now  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402
from halo_frugal.verify import RecordCheckError  # noqa: E402

URL_A = "https://docs.vllm.ai/usage/limits"
URL_B = "https://docs.vllm.ai/usage/errors"
QUOTE_A = "The default request timeout is 30 seconds for the public API."
QUOTE_B = "The error code E_RATE_LIMIT means the client must wait and retry."
PAGE_A = f"# Limits\n\n{QUOTE_A}\n\nThe public API guide is the source for this limit.\n"
PAGE_B = f"# Errors\n\n{QUOTE_B}\n\nThe public API guide is the source for this error.\n"


def _page(url: str, markdown: str) -> SavedPage:
    text = markdown if markdown.endswith("\n") else markdown + "\n"
    return SavedPage(
        url=url,
        domain="llm-inference",
        site="vllm",
        status_code=200,
        markdown=text,
        kept=True,
        drop_reason=None,
        content_hash=content_hash(text),
        fetched_at=utc_now(),
    )


def _plant(raw: Path, pages: list[SavedPage]) -> None:
    directory = raw / "llm-inference" / "vllm"
    directory.mkdir(parents=True)
    payload = {"pages": [page.to_json() for page in pages]}
    (directory / "pages.json").write_text(json.dumps(payload), encoding="utf-8")
    manifest = empty_manifest(10000, 3400)
    manifest["sites"] = [
        {
            "domain": "llm-inference",
            "site": "vllm",
            "active": True,
            "storage": "llm-inference/vllm",
        }
    ]
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _records() -> list[dict]:
    rows = []
    for index in range(7):
        rows.append(
            {
                "question_type": "exact_parameter",
                "question": f"What is the documented default request timeout number {index} for this API?",
                "answer": "30 seconds",
                "required_facts": ["30 seconds"],
                "gold_quotes": [{"url": URL_A, "quote": QUOTE_A}],
                "is_answerable": True,
            }
        )
    for index in range(6):
        rows.append(
            {
                "question_type": "multi_hop",
                "question": f"How do the documented timeout and the rate limit error interact in case {index}?",
                "answer": "The timeout is 30 seconds and the error is E_RATE_LIMIT.",
                "required_facts": ["30 seconds", "E_RATE_LIMIT"],
                "gold_quotes": [
                    {"url": URL_A, "quote": QUOTE_A},
                    {"url": URL_B, "quote": QUOTE_B},
                ],
                "is_answerable": True,
            }
        )
    for index in range(5):
        rows.append(
            {
                "question_type": "troubleshooting",
                "question": f"What does the documented rate limit error require the client to do in note {index}?",
                "answer": "Wait and retry.",
                "required_facts": ["E_RATE_LIMIT"],
                "gold_quotes": [{"url": URL_B, "quote": QUOTE_B}],
                "is_answerable": True,
            }
        )
    for index in range(2):
        rows.append(
            {
                "question_type": "abstention",
                "question": f'Where does the documentation define "missing_token_{index}" for this public API?',
                "answer": "The documentation does not contain the fact.",
                "required_facts": [],
                "gold_quotes": [],
                "gold_urls": [URL_A],
                "is_answerable": False,
            }
        )
    return rows


class CountingTransport:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0
        self.urls: list[str] = []
        self.models: list[str] = []
        self.users: list[str] = []

    def __call__(self, url: str, body: dict, headers: dict) -> tuple[int, dict]:
        self.calls += 1
        self.urls.append(url)
        self.models.append(body["model"])
        self.users.extend(
            message["content"] for message in body["messages"] if message.get("role") == "user"
        )
        assert body["temperature"] == 0
        assert body["max_tokens"] == 32000
        assert body["reasoning_effort"] == "low"
        assert headers["Authorization"].startswith("Bearer ")
        return 200, {"choices": [{"message": {"content": self.content}}]}


def _load_generate_script():
    script = ROOT / "project" / "scripts" / "generate_dataset.py"
    spec = importlib.util.spec_from_file_location("generate_dataset_under_test", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GenerateTests(unittest.TestCase):
    def test_writer_settings_prefer_overrides_then_nebius(self) -> None:
        custom = resolve_writer_settings(
            {
                "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
                "LLM_API_KEY": "from-llm",
                "NEBIUS_API_KEY": "from-nebius",
                "LLM_MODEL": "mistral-small",
            }
        )
        self.assertEqual(custom.base_url, "https://openrouter.ai/api/v1/")
        self.assertEqual(custom.api_key, "from-llm")
        self.assertEqual(custom.model, "mistral-small")
        default = resolve_writer_settings({"NEBIUS_API_KEY": "from-nebius", "LLM_MODEL": "Qwen/Qwen3-4B"})
        self.assertEqual(default.base_url, NEBIUS_BASE_URL)
        self.assertEqual(default.api_key, "from-nebius")

    def test_dotenv_does_not_override_the_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("HALO_FRUGAL_TEST_KEY=from-file\n", encoding="utf-8")
            os.environ["HALO_FRUGAL_TEST_KEY"] = "from-env"
            try:
                load_dotenv(path)
                self.assertEqual(os.environ["HALO_FRUGAL_TEST_KEY"], "from-env")
            finally:
                os.environ.pop("HALO_FRUGAL_TEST_KEY", None)

    def test_pilot_quotas_cache_and_no_train_file(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("vllm")
        content = json.dumps({"records": _records()})
        transport = CountingTransport(content)
        client = ChatCompletionsClient(
            resolve_writer_settings({"NEBIUS_API_KEY": "test-key", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            artifacts = root / "artifacts"
            _plant(raw, [_page(URL_A, PAGE_A), _page(URL_B, PAGE_B)])
            code = generate_pilot(
                slots=(slot,),
                matrix=matrix,
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                seed=0,
            )
            self.assertEqual(code, 0)
            self.assertEqual(transport.calls, 1)
            self.assertEqual(transport.urls, ["https://api.tokenfactory.nebius.com/v1/chat/completions"])
            self.assertEqual(transport.models, ["unit-model"])
            lines = (artifacts / "pilot" / "vllm.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 20)
            counts: dict[str, int] = {}
            for line in lines:
                record = json.loads(line)
                counts[record["question_type"]] = counts.get(record["question_type"], 0) + 1
                self.assertEqual(record["split"], "train")
                verify_record(record, {URL_A: _page(URL_A, PAGE_A).markdown, URL_B: _page(URL_B, PAGE_B).markdown})
            self.assertEqual(counts, {"exact_parameter": 7, "multi_hop": 6, "troubleshooting": 5, "abstention": 2})
            self.assertFalse((artifacts / "dataset" / "train.jsonl").exists())
            again = generate_pilot(
                slots=(slot,),
                matrix=matrix,
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                seed=0,
            )
            self.assertEqual(again, 0)
            self.assertEqual(transport.calls, 1)

    def test_collapsed_whitespace_quote_is_stored_verbatim(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("vllm")
        verbatim = QUOTE_A.replace("timeout is", "timeout\nis")
        page = PAGE_A.replace(QUOTE_A, verbatim)
        transport = CountingTransport(json.dumps({"records": _records()}))
        client = ChatCompletionsClient(
            resolve_writer_settings({"NEBIUS_API_KEY": "test-key", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            records, notes = generate_site(
                slot=slot,
                pages=[_page(URL_A, page), _page(URL_B, PAGE_B)],
                quotas=matrix.pilot_quotas,
                seed=0,
                client=client,
                cache_dir=Path(tmp),
            )
        self.assertEqual(notes, [])
        stored = next(
            record["gold_quotes"][0]["quote"]
            for record in records
            if record["gold_quotes"] and record["gold_quotes"][0]["url"] == URL_A
        )
        self.assertEqual(stored, verbatim)
        self.assertIn(stored, _page(URL_A, page).markdown)

    def test_markdown_escape_and_type_alias_parse(self) -> None:
        content = json.dumps(
            {
                "records": [
                    {
                        "type": "exact_parameter",
                        "question": "What is the rate?",
                        "answer": "One.",
                        "required_facts": ["request_rate"],
                        "gold_quotes": [{"url": URL_A, "quote": "request_rate"}],
                    }
                ]
            }
        )
        # The model writes a markdown escape inside an otherwise valid JSON string.
        broken = content.replace("request_rate", "request\\_rate")
        with self.assertRaises(json.JSONDecodeError):
            json.loads(broken)
        rows = parse_records(broken)
        self.assertEqual(rows[0]["type"], "exact_parameter")
        self.assertIn("request_rate", rows[0]["gold_quotes"][0]["quote"])
        matrix = load_matrix()
        record = normalize_candidate(rows[0], matrix.slot_by_site("vllm"))
        self.assertEqual(record["question_type"], "exact_parameter")
        curly = {
            "type": "abstention",
            "question": "What is the \u201cdefault TCP port used by vllm serve\u201d?",
            "answer": "The documentation does not contain the fact.",
            "required_facts": [],
            "gold_quotes": [],
            "gold_urls": [URL_A],
        }
        abstention = normalize_candidate(curly, matrix.slot_by_site("vllm"))
        self.assertIn('"default TCP port used by vllm serve"', abstention["question"])

    def test_empty_writer_answer_is_not_cached(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("vllm")
        transport = CountingTransport("  ")
        client = ChatCompletionsClient(
            resolve_writer_settings({"NEBIUS_API_KEY": "test-key", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            artifacts = root / "artifacts"
            _plant(raw, [_page(URL_A, PAGE_A), _page(URL_B, PAGE_B)])
            code = generate_pilot(
                slots=(slot,),
                matrix=matrix,
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                seed=0,
            )
            self.assertEqual(code, 1)
            self.assertEqual(list((artifacts / "writer_cache").glob("*.json")), [])
            again = generate_pilot(
                slots=(slot,),
                matrix=matrix,
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                seed=0,
            )
            self.assertEqual(again, 1)
            self.assertEqual(transport.calls, 2)

    def test_bad_quote_and_present_abstention_fact_are_rejected(self) -> None:
        matrix = load_matrix()
        slot = matrix.slot_by_site("vllm")
        rows = _records()
        rows[0]["gold_quotes"] = [
            {
                "url": URL_A,
                "quote": "This sentence is long enough to be a quote and is not on the page.",
            }
        ]
        rows[-1]["question"] = 'Where does the documentation define "E_RATE_LIMIT" for this public API?'
        transport = CountingTransport(json.dumps({"records": rows}))
        client = ChatCompletionsClient(
            resolve_writer_settings({"LLM_API_KEY": "k", "LLM_MODEL": "unit-model", "OPENAI_BASE_URL": "https://example.test/v1"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            artifacts = root / "artifacts"
            _plant(raw, [_page(URL_A, PAGE_A), _page(URL_B, PAGE_B)])
            code = generate_pilot(
                slots=(slot,),
                matrix=matrix,
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                seed=1,
            )
            self.assertEqual(code, 1)
            self.assertFalse((artifacts / "pilot" / "vllm.jsonl").exists())
            report = json.loads((artifacts / "pilot" / "shortfall.json").read_text(encoding="utf-8"))
            self.assertIn("vllm", report)
            self.assertTrue(any("exact_parameter" in item or "quote" in item for item in report["vllm"]))
            self.assertTrue(any("abstention" in item or "appears" in item for item in report["vllm"]))
            self.assertFalse((artifacts / "dataset" / "train.jsonl").exists())

    def test_pages_for_writer_drops_exact_segments(self) -> None:
        pages = [
            _page("https://docs.vllm.ai/api/dump", "generated api dump\n"),
            _page("https://docs.vllm.ai/reference/models", "reference index\n"),
            _page("https://docs.vllm.ai/_modules/foo", "module listing\n"),
            _page("https://docs.vllm.ai/generated/bar", "generated listing\n"),
            _page("https://docs.vllm.ai/usage/api-keys", "api-keys stays\n"),
            _page("https://docs.firecrawl.dev/api-reference/endpoint/agent", "endpoint dump\n"),
            _page(URL_A, PAGE_A),
        ]
        kept = [page.url for page in pages_for_writer(pages)]
        self.assertEqual(
            kept,
            ["https://docs.vllm.ai/usage/api-keys", URL_A],
        )

    def test_fit_writer_pages_drops_the_longest_when_over_budget(self) -> None:
        short = _page("https://docs.sglang.io/docs/a", "a" * 10)
        middle = _page("https://docs.sglang.io/docs/b", "b" * 20)
        long = _page("https://docs.sglang.io/docs/c", "c" * 50)
        self.assertEqual(
            [page.url for page in fit_writer_pages([long, short, middle], budget=40)],
            [short.url, middle.url],
        )
        same = fit_writer_pages([long, short], budget=1000)
        self.assertEqual([page.url for page in same], [long.url, short.url])

    def test_sites_flag_writes_slice_and_skips_api_pages(self) -> None:
        marker = "API_DUMP_MARKER"
        kept_marker = "API_KEYS_KEPT"
        dump_url = "https://docs.vllm.ai/api/dump"
        keys_url = "https://docs.vllm.ai/usage/api-keys"
        dump = f"# Dump\n\n{marker} appears only on the generated API page.\n"
        keys = f"# Keys\n\n{kept_marker} is a real guide page, not an API dump.\n"
        transport = CountingTransport(json.dumps({"records": _records()}))
        client = ChatCompletionsClient(
            resolve_writer_settings({"NEBIUS_API_KEY": "test-key", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        generate = _load_generate_script()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            artifacts = root / "artifacts"
            _plant(
                raw,
                [
                    _page(URL_A, PAGE_A),
                    _page(URL_B, PAGE_B),
                    _page(dump_url, dump),
                    _page(keys_url, keys),
                ],
            )
            refused = generate.main(
                ["--pilot", "--sites", "vllm"],
                client=client,
                raw_root=raw,
                artifacts_root=artifacts,
            )
            self.assertEqual(refused, 1)
            self.assertEqual(transport.calls, 0)
            slice_dir = artifacts / "slice"
            slice_dir.mkdir(parents=True)
            (slice_dir / "shortfall.json").write_text(
                json.dumps({"firecrawl": ["multi_hop: have 4, need 6"]}) + "\n",
                encoding="utf-8",
            )
            code = generate.main(
                ["--sites", "vllm", "--seed", "0"],
                client=client,
                raw_root=raw,
                artifacts_root=artifacts,
            )
            self.assertEqual(code, 0)
            lines = (artifacts / "slice" / "vllm.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 20)
            counts: dict[str, int] = {}
            for line in lines:
                record = json.loads(line)
                counts[record["question_type"]] = counts.get(record["question_type"], 0) + 1
            self.assertEqual(
                counts,
                {"exact_parameter": 7, "multi_hop": 6, "troubleshooting": 5, "abstention": 2},
            )
            self.assertFalse((artifacts / "dataset" / "train.jsonl").exists())
            report = json.loads((artifacts / "slice" / "shortfall.json").read_text(encoding="utf-8"))
            self.assertEqual(list(report), ["firecrawl"])
            self.assertEqual(len(transport.users), 1)
            self.assertNotIn(marker, transport.users[0])
            self.assertNotIn(dump_url, transport.users[0])
            self.assertIn(kept_marker, transport.users[0])
            self.assertIn(URL_A, transport.users[0])
            again = generate.main(
                ["--sites", "vllm", "--seed", "0"],
                client=client,
                raw_root=raw,
                artifacts_root=artifacts,
            )
            self.assertEqual(again, 0)
            self.assertEqual(transport.calls, 1)

    def test_published_splits_are_refused_without_a_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            message = refuse_published(Path(tmp))
        self.assertIn("refused", message)
        script = ROOT / "project" / "scripts" / "generate_dataset.py"
        # Importing the script must not open a network connection.
        import importlib.util

        spec = importlib.util.spec_from_file_location("generate_dataset_script", script)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            code = module.main(["--splits", "train"], artifacts_root=Path(tmp))
        self.assertEqual(code, 1)

    def test_verify_names_a_bad_quote(self) -> None:
        record = _records()[0]
        record["id"] = "deadbeef1234"
        record["gold_quotes"] = [
            {"url": URL_A, "quote": "This sentence is long enough to be a quote and is not on the page."}
        ]
        record["gold_urls"] = [URL_A]
        with self.assertRaises(RecordCheckError) as caught:
            verify_record(record, {URL_A: PAGE_A, URL_B: PAGE_B})
        self.assertIn("deadbeef1234", str(caught.exception))

    def test_published_test_split_requires_writer_freeze(self) -> None:
        matrix = load_matrix()
        transport = CountingTransport("[]")
        client = ChatCompletionsClient(
            resolve_writer_settings({"LLM_API_KEY": "k", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            gate = artifacts / "model_gate"
            gate.mkdir(parents=True)
            (gate / "decision.json").write_text(
                json.dumps({"locked": True, "model": "Qwen/Qwen3-4B"}) + "\n",
                encoding="utf-8",
            )
            _plant(root / "raw", [_page(URL_A, PAGE_A), _page(URL_B, PAGE_B)])
            code, message = generate_published(
                slots=(matrix.slot_by_site("tgi"),),
                raw_root=root / "raw",
                artifacts_root=artifacts,
                client=client,
                splits=("test",),
                seed=0,
            )
            self.assertEqual(code, 1)
            self.assertIn("writer_freeze", message)
            self.assertEqual(transport.calls, 0)
            self.assertFalse((artifacts / "dataset" / "test.jsonl").exists())

    def test_published_train_writes_freeze_and_rows(self) -> None:
        matrix = load_matrix()
        rows = []
        for index in range(63):
            rows.append(
                {
                    "question_type": "exact_parameter",
                    "question": f"What is the documented default request timeout number {index} for this public API?",
                    "answer": "30 seconds",
                    "required_facts": ["30 seconds"],
                    "gold_quotes": [{"url": URL_A, "quote": QUOTE_A}],
                }
            )
        for index in range(54):
            rows.append(
                {
                    "question_type": "multi_hop",
                    "question": f"How do the documented timeout and the rate limit error interact in case {index}?",
                    "answer": "The timeout is 30 seconds and the error is E_RATE_LIMIT.",
                    "required_facts": ["30 seconds", "E_RATE_LIMIT"],
                    "gold_quotes": [
                        {"url": URL_A, "quote": QUOTE_A},
                        {"url": URL_B, "quote": QUOTE_B},
                    ],
                }
            )
        for index in range(45):
            rows.append(
                {
                    "question_type": "troubleshooting",
                    "question": f"What does the documented rate limit error require the client to do in note {index}?",
                    "answer": "Wait and retry.",
                    "required_facts": ["E_RATE_LIMIT"],
                    "gold_quotes": [{"url": URL_B, "quote": QUOTE_B}],
                }
            )
        for index in range(18):
            rows.append(
                {
                    "question_type": "abstention",
                    "question": f'Where does the documentation define "missing_token_{index}" for this public API?',
                    "answer": "The documentation does not contain the fact.",
                    "gold_urls": [URL_A],
                }
            )
        transport = CountingTransport(json.dumps({"records": rows}))
        client = ChatCompletionsClient(
            resolve_writer_settings({"LLM_API_KEY": "k", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            gate = artifacts / "model_gate"
            gate.mkdir(parents=True)
            (gate / "decision.json").write_text(
                json.dumps({"locked": True, "model": "Qwen/Qwen3-4B"}) + "\n",
                encoding="utf-8",
            )
            raw = root / "raw"
            _plant(raw, [_page(URL_A, PAGE_A), _page(URL_B, PAGE_B)])
            code, message = generate_published(
                slots=(matrix.slot_by_site("vllm"),),
                raw_root=raw,
                artifacts_root=artifacts,
                client=client,
                splits=("train",),
                seed=3,
            )
            self.assertEqual(code, 0, message)
            lines = (artifacts / "dataset" / "train.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 180)
            manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["writer_freeze"], writer_freeze_value("unit-model", 3))
            self.assertFalse((artifacts / "dataset" / "test.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
