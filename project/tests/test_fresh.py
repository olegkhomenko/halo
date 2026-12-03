"""Fresh eval refuses matrix roots, keeps train intact, and resumes without a second scrape."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import collect_fresh  # noqa: E402
from halo_frugal.envfile import resolve_writer_settings  # noqa: E402
from halo_frugal.generate import ChatCompletionsClient, write_jsonl  # noqa: E402
from halo_frugal.sites import load_matrix  # noqa: E402

QUOTE_A = "The default request timeout is 30 seconds for the public API."
QUOTE_B = "The error code E_RATE_LIMIT means the client must wait and retry."
PAGE = (
    f"# Guide\n\n{QUOTE_A}\n\n{QUOTE_B}\n\n"
    "The public API guide is the source for this limit and this error.\n"
)


def _load_script(name: str):
    path = ROOT / "project" / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CountingCrawl:
    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.scraped: list[str] = []
        self.maps = 0

    def map_url(self, root: str) -> tuple[list[str], int]:
        self.maps += 1
        return list(self.pages), 1

    def scrape_url(self, url: str) -> tuple[dict, int]:
        self.scraped.append(url)
        return {"status_code": 200, "markdown": self.pages[url]}, 1


class FreshTests(unittest.TestCase):
    def test_matrix_root_is_refused(self) -> None:
        script = _load_script("generate_fresh_eval.py")
        crawl = CountingCrawl({})

        def writer(messages, seed):
            del messages, seed
            raise AssertionError("writer called")

        code = script.main(
            ["--url", "https://docs.ollama.com", "--limit", "5"],
            client=crawl,
            writer=writer,
        )
        self.assertEqual(code, 1)
        self.assertEqual(crawl.maps, 0)
        self.assertEqual(crawl.scraped, [])

    def test_duplicate_fresh_row_does_not_rewrite_train(self) -> None:
        script = _load_script("generate_fresh_eval.py")
        root_url = "https://docs.example-unseen.dev"
        url_a = root_url + "/limits"
        url_b = root_url + "/errors"
        shared = "What is the documented default request timeout number 0 for this public API?"
        train_row = {
            "id": "trainoverlap01",
            "domain": "llm-inference",
            "site": "vllm",
            "split": "train",
            "question_type": "exact_parameter",
            "question": shared,
            "answer": "30 seconds",
            "required_facts": ["30 seconds"],
            "gold_urls": [url_a],
            "gold_quotes": [{"url": url_a, "quote": QUOTE_A}],
            "is_answerable": True,
        }
        rows = []
        for index in range(7):
            question = shared if index == 0 else (
                f"What is the documented default request timeout number {index} for this public API?"
            )
            rows.append(
                {
                    "question_type": "exact_parameter",
                    "question": question,
                    "answer": "30 seconds",
                    "required_facts": ["30 seconds"],
                    "gold_quotes": [{"url": url_a, "quote": QUOTE_A}],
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
                        {"url": url_a, "quote": QUOTE_A},
                        {"url": url_b, "quote": QUOTE_B},
                    ],
                }
            )
        for index in range(5):
            rows.append(
                {
                    "question_type": "troubleshooting",
                    "question": f"What does the documented rate limit error require the client to do in note {index}?",
                    "answer": "Wait and retry.",
                    "required_facts": ["E_RATE_LIMIT"],
                    "gold_quotes": [{"url": url_b, "quote": QUOTE_B}],
                }
            )
        for index in range(2):
            rows.append(
                {
                    "question_type": "abstention",
                    "question": f'Where does the documentation define "missing_token_{index}" for this public API?',
                    "answer": "The documentation does not contain the fact.",
                    "gold_urls": [url_a],
                }
            )
        transport_calls = {"n": 0}

        def transport(url, body, headers):
            del url, body, headers
            transport_calls["n"] += 1
            return 200, {"choices": [{"message": {"content": json.dumps({"records": rows})}}]}

        writer = ChatCompletionsClient(
            resolve_writer_settings({"LLM_API_KEY": "k", "LLM_MODEL": "unit-model"}),
            transport=transport,
        )
        crawl = CountingCrawl(
            {
                url_a: f"# Limits\n\n{QUOTE_A}\n\nThe public API guide is the source for this limit.\n",
                url_b: f"# Errors\n\n{QUOTE_B}\n\nThe public API guide is the source for this error.\n",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            artifacts = root / "artifacts"
            write_jsonl(artifacts / "dataset" / "train.jsonl", [train_row])
            before = (artifacts / "dataset" / "train.jsonl").read_bytes()
            code = script.main(
                ["--url", root_url, "--limit", "10"],
                client=crawl,
                writer=writer,
                raw_root=raw,
                artifacts_root=artifacts,
                matrix=load_matrix(),
            )
            self.assertEqual(code, 0)
            self.assertEqual((artifacts / "dataset" / "train.jsonl").read_bytes(), before)
            omitted = json.loads((artifacts / "fresh" / "omitted.json").read_text(encoding="utf-8"))
            self.assertTrue(omitted)
            self.assertEqual(omitted[0]["kept_id"], "trainoverlap01")
            fresh_lines = (artifacts / "fresh" / "docs.example-unseen.dev.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(shared, fresh_lines)
            self.assertIn('"split": "fresh"', fresh_lines)

    def test_resume_does_not_scrape_saved_pages_again(self) -> None:
        matrix = load_matrix()
        root_url = "https://docs.example-unseen.dev"
        url = root_url + "/guide"
        crawl = CountingCrawl({url: f"# Guide\n\n{PAGE}"})
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            collect_fresh(url=root_url, limit=10, matrix=matrix, raw_root=raw, client=crawl)
            first = list(crawl.scraped)
            self.assertEqual(first, [url])
            collect_fresh(url=root_url, limit=10, matrix=matrix, raw_root=raw, client=crawl)
            self.assertEqual(crawl.scraped, first)
            self.assertEqual(crawl.maps, 1)


if __name__ == "__main__":
    unittest.main()
