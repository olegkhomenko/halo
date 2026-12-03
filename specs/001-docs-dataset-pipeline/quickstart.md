# Quickstart: Documentation dataset pipeline

Validation guide for the pipeline planned in [plan.md](plan.md). Commands assume the repository root and Python 3.12. They do not import Halo and they do not install into the Halo image.

## Prerequisites

- Python 3.12 on the host.
- `FIRECRAWL_API_KEY` in the environment for a live crawl. Unit tests do not need it.
- `WRITER_BASE_URL`, `WRITER_API_KEY`, and `WRITER_MODEL` for a live generate. A cache hit does not need them.
- `HF_TOKEN` only for `export_dataset.py`.
- The first implementation edit adds these lines to `.gitignore`:

```gitignore
project/raw_crawl/
project/artifacts/
```

## 1. Pilot crawl and rows

vLLM, Stripe, and DuckDB are the first live commands.

```bash
python project/scripts/crawl_matrix.py --pilot
python project/scripts/generate_dataset.py --pilot
python project/scripts/inspect_sample.py --seed 0
```

Expected: the manifest lists `vllm`, `stripe`, and `duckdb` only. Each site has at most 40 scrapes plus one map credit. `project/artifacts/pilot/` has 20 rows per site, with 7 `exact_parameter`, 6 `multi_hop`, 5 `troubleshooting`, and 2 `abstention`. Each `multi_hop` row has at least two `gold_quotes` entries from different URLs. `project/artifacts/dataset/train.jsonl` is absent. The inspection report contains the pilot training rows when they are copied into the report input, or the command reports that the published train split is empty. Ollama is not in the pilot.

Spend for this step is on the order of 3 map calls plus up to 120 scrapes (about 123 credits), taken from the 10,000-credit budget.

## 2. Model gate

```bash
python project/scripts/run_model_gate.py --seed 0
```

Expected: the command collects 20 verified rows from at least two test sites in different domains (`tgi` and `ray`), with a page cap of 20 and quotas 7, 6, 5, and 2. It scores `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B` and writes `project/artifacts/model_gate/decision.json`. It does not edit the competition manifest or the Model line. A missing or failed smoke leaves the Hub id unlocked. A live collect needs Firecrawl and a writer. The offline tests inject those clients and open no socket.

## 3. Published generation after the lock

Run this only after `decision.json` has `locked: true` and a model string, and after a real smoke has passed.

```bash
python project/scripts/generate_dataset.py --splits train,val
python project/scripts/generate_dataset.py --splits test
```

Expected before that lock: the command exits non-zero and writes no published JSONL. After the lock, train and val write `writer_freeze`, then test. `--splits test` without a matching freeze exits non-zero unless `--regenerate-all` is set.

## 4. Resume

Stop `crawl_matrix.py` after the first site has saved some pages, then run the same command again.

Expected: `resume_count` increases. URLs already in `pages.json` are not sent to `/v2/scrape`. `scrape_credits` does not rise for those URLs.

## 5. Fresh site

```bash
python project/scripts/generate_fresh_eval.py --url https://docs.ollama.com --limit 5
python project/scripts/generate_fresh_eval.py --url https://docs.example-unseen.dev --limit 5
```

Expected: the Ollama command exits non-zero and spends nothing, because that host is in the matrix. The unseen host writes `fresh` rows that validate against [contracts/record.schema.json](contracts/record.schema.json), builds `project/artifacts/index/fresh/`, and leaves `train.jsonl`, `val.jsonl`, and `test.jsonl` unchanged.

## 6. Export gate

```bash
python project/scripts/export_dataset.py --repo <user>/halo-frugal-docs
```

Expected before the full quotas exist: the command exits non-zero and names the row-count gate. It does not create a public repository. After the gates pass, the Hub repo is private and the card names the White Circle Halo Competition, the sites, the splits, and the record fields.

## 7. Host tests, no network

After the package and fixtures exist:

```bash
python -m unittest discover -s project/tests -v
```

Expected: the path filter drops a `/blog/` URL and a `/changelog/` URL before any scrape credit. A quote shorter than 40 characters, a quote missing from its own page, a `multi_hop` row with one quote, and an abstention whose fact appears in the fixture page all fail verification. A second crawl of a fixture URL adds zero credits. A primary fixture with 10 kept pages and a backup fixture with 30 kept pages sets `substituted` and points generation at the backup. The same query on the same fixture index returns the same URL order twice.

## Out of scope for this check

Halo GRPO training, reward setup, and a Gemma 4 run are not part of this pipeline. The pilot rows are the input a later smoke test can point at.
