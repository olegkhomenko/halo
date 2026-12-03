# CLI contract

Scripts live under `project/scripts/` and run with the interpreter. They read `FIRECRAWL_API_KEY` from the environment when they call Firecrawl. They exit 0 on success and non-zero on a refused credit, a failed gate, or a shortfall. Paths are relative to the repository root.

Shared flags:

| Flag | Default | Meaning |
|---|---|---|
| `--sites <id,id>` | all matrix slots | Limit to these site ids |
| `--pilot` | off | Three sites (`vllm`, `stripe`, `duckdb`), 40 scrapes, 20 rows, output under `project/artifacts/pilot/` |
| `--seed <int>` | 0 | Generation and inspection seed |

## crawl_matrix.py

Collect and clean matrix slots.

```bash
python project/scripts/crawl_matrix.py [--sites vllm,stripe] [--pilot]
```

Writes `project/raw_crawl/` and updates `manifest.json`. A second run skips saved URLs and adds no credit for them. Refuses a map or scrape that would push matrix spend past 3,400. When a primary keeps fewer than 30 pages and `backup_url` is set, collects the backup under the same cap.

## generate_dataset.py

Write verified rows from the active cleaned pages.

```bash
python project/scripts/generate_dataset.py [--pilot] [--splits train,val] [--regenerate-all]
```

Requires `WRITER_BASE_URL`, `WRITER_API_KEY`, and `WRITER_MODEL` unless every prompt is already in the writer cache. `--splits test` requires a matching `writer_freeze` unless `--regenerate-all` is set. Exits non-zero and writes a shortfall report when a site cannot fill its quota. Does not write the published JSONL in `--pilot` mode.

## generate_fresh_eval.py

```bash
python project/scripts/generate_fresh_eval.py --url https://example.com/docs --limit 20 [--url https://other.example/docs]
```

Refuses a URL whose host and path prefix match a matrix root, including `https://docs.ollama.com`. Refuses a limit below 1 or a limit that would exceed unused credits. Collects with map plus filtered scrape, builds `project/artifacts/index/fresh/`, and writes `project/artifacts/fresh/<host>.jsonl` records that match [record.schema.json](record.schema.json). A fresh row that near-duplicates train, val, or test is omitted and listed. Those three files are not modified.

## build_index.py

```bash
python project/scripts/build_index.py --split train [--mode bm25|hybrid]
```

Reads kept pages for that split and writes `project/artifacts/index/<split>/`. The same corpus produces the same term statistics.

Lookup used by later training, not a network service:

- `search_docs(split, query, k, mode)` returns `[{url, title, score, snippet}]` in score order.
- `open_page(split, url)` returns the cleaned markdown or raises a not-found error.

`--live` is a separate flag on a search helper and is off here. The live helper records `live_search_credits` before `POST /v2/search`.

## inspect_sample.py

```bash
python project/scripts/inspect_sample.py [--seed 0] [--n 100]
```

Writes `project/artifacts/reports/inspect-<seed>.md` from `train.jsonl`. Each sampled row includes every `gold_quotes` entry and the quote-check result.

## export_dataset.py

```bash
python project/scripts/export_dataset.py --repo <user>/halo-frugal-docs [--public]
```

Runs the quote check, the duplicate check, and the row-count check first. On failure, uploads nothing and names the gate. On success, uploads the JSONL splits and a dataset card to a private Hub repo. `--public` is the only way to change visibility. Requires `HF_TOKEN` in the environment. The pilot directory is not uploaded.

## eval_model.py

```bash
python project/scripts/eval_model.py --split test --index project/artifacts/index/test --rows project/artifacts/dataset/test.jsonl --checkpoint <path-or-hub-id> --seed 0
```

Scores only the published test split. A row whose `split` is not `test`, or a `--split` other than `test`, exits non-zero. The process reads the local index, writes `project/artifacts/eval/<checkpoint>-seed<n>.json`, and reprints the primary block. It opens no socket and reads no API key. The same seed, rows, index, and checkpoint reprint the same block.

`--secondary-judge` is off by default. Any value exits non-zero before HTTP. When the endpoint matches the writer endpoint the message says the secondary judge points at the writer.

## run_model_gate.py

```bash
python project/scripts/run_model_gate.py --seed 0 [--smoke-log <path>]
```

Collects the gate sample when `project/artifacts/model_gate/sample.jsonl` is missing, builds `project/artifacts/model_gate/index/`, and runs `eval_model.py` once for `Qwen/Qwen3-4B` and once for `Qwen/Qwen3.5-4B`. Reports and `decision.json` land in `project/artifacts/model_gate/`. A question that near-duplicates train or val writes no winner. A shortfall writes `shortfall.json` and exits non-zero. The command does not edit the competition manifest or the one-page description, and it does not launch Halo. `--smoke-log` is an already written log. Without a passed smoke the Hub id stays unlocked.

A live collect needs an injected Firecrawl client and a writer client. Without them, and with no sample file yet, the command exits non-zero and opens no socket. Train, val, and test files are left unchanged.

## sites.json

Versioned at `project/sites.json`. One object per slot with `domain`, `site`, `split`, `root_url`, `backup_url`, `page_limit`, optional `include_prefixes`, and optional `extra_exclude_segments`. Also holds `exclude_segments`, `matrix_cap_credits` (3400), `budget_credits` (10000), `min_kept_pages` (30), `pilot_sites`, `pilot_page_limit` (40), `pilot_rows` (20), `live_search_credits` (2), `gate_sites`, `gate_page_limit` (20), `gate_rows` (20), and `gate_quotas` (7, 6, 5, 2).
