# Implementation Plan: Documentation dataset pipeline

**Branch**: `work` | **Date**: 2026-12-02 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-docs-dataset-pipeline/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command; its definition describes the execution workflow.

## Summary

Build a host-side pipeline that collects the 28-site documentation matrix, cleans it, and writes grounded question records for a later Halo GRPO run. Discovery is a Firecrawl `map` call. Page fetch is a path-filtered Firecrawl `scrape`. Records use `gold_quotes` as a list of `{url, quote}` pairs. A `--pilot` run produces 20 verified rows on each of three sites. A primary site with fewer than 30 cleaned pages can be replaced by one configured backup. All of this lives under `project/`. Halo's package, trainers, and lockfile stay untouched. `project/raw_crawl/` and `project/artifacts/` stay out of git.

## Technical Context

**Language/Version**: Python 3.12, standard library for collection, cleaning, checks, and the local index. The host runs the pipeline. The Halo image is not required for it.

**Primary Dependencies**: Firecrawl HTTP API (`POST /v2/map`, `POST /v2/scrape`, optional `POST /v2/search`). An OpenAI-compatible chat endpoint for the question writer (Nebius Token Factory or OpenRouter). `huggingface_hub` only for the export command. No dependency is added to Halo's `pyproject.toml` or `uv.lock`.

**Storage**: JSON and JSONL files. Raw pages and the manifest under `project/raw_crawl/` (gitignored). Datasets, pilot output, writer cache, indexes, and reports under `project/artifacts/` (gitignored). Versioned inputs are `project/sites.json` and the `project/` package.

**Testing**: `python -m unittest discover -s project/tests` on the host. Tests use saved fixtures and a fake HTTP transport. They do not call Firecrawl, the writer, or the Hub.

**Target Platform**: The participant's machine for collection and generation. Later Halo training consumes the exported dataset and the local index. This plan does not launch training.

**Performance Goals**: A resumed site spends zero credits on pages already saved. A pilot of three sites finishes on a few hundred credits. The full matrix stays at or under 3,400 credits. Index lookup for a fixed corpus returns the same order on every run.

**Constraints**: 10,000 Firecrawl credits total. Matrix cap 3,400, including map credits and any backup that is fetched. One map call costs 1 credit. One markdown scrape costs 1 credit. Credential and writer keys stay in the environment. No Halo core edit. No secret in the repo. Test rows are generated only after the writer settings are frozen.

**Scale/Scope**: 7 domains, 28 published slots, about 110 scraped pages per site, 2,520 train rows, 490 validation rows, and 490 test rows at the default quotas. Pilot: 3 sites, 40 scraped pages, 20 rows each.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

`.specify/memory/constitution.md` is still the unmodified Spec Kit template. It names no ratified principle, so it adds no gate.

These competition rules bind the plan anyway. Each one passes:

- Pipeline code, config, and tests sit under `project/`. `halo/`, `scripts/`, `examples/`, `pyproject.toml`, and `uv.lock` are not modified.
- `project/raw_crawl/` and `project/artifacts/` are gitignored. The first implementation change adds those two lines to `.gitignore`.
- The manifest and the dataset contain no API key. Keys are read from the environment.
- Question text, quotes, and checks are produced by the versioned scripts. Nothing in the dataset addresses a reviewer or a judge.
- Numbers written into `competition/submission.yaml` wait until a run measures them. This plan records no measured result.
- The public fresh-items command is `project/scripts/generate_fresh_eval.py`, invoked with the interpreter.

## Project Structure

### Documentation (this feature)

```text
specs/001-docs-dataset-pipeline/
├── plan.md              # This file
├── research.md          # Phase 0
├── data-model.md        # Phase 1
├── quickstart.md        # Phase 1
├── contracts/           # Phase 1
│   ├── record.schema.json
│   ├── cli.md
│   └── firecrawl.md
├── checklists/
│   └── requirements.md
└── tasks.md             # /speckit.tasks, not created here
```

### Source Code (repository root)

```text
project/
├── sites.json                 # 28 slots, limits, exclude segments, optional backups
├── src/halo_frugal/
│   ├── __init__.py
│   ├── schema.py              # record, page, manifest
│   ├── sites.py               # matrix, pilot selection, backup rule
│   ├── firecrawl_client.py    # map, scrape, optional search
│   ├── collect.py             # resume, credit cap, path filter
│   ├── clean.py               # status, language, boilerplate, dedup
│   ├── generate.py            # writer client, cache, quotas
│   ├── verify.py              # quotes, MinHash, inspection report
│   ├── index_store.py         # BM25 and hybrid lookup
│   └── export_hub.py          # private Hub upload and dataset card
├── scripts/
│   ├── crawl_matrix.py
│   ├── generate_dataset.py
│   ├── generate_fresh_eval.py
│   ├── build_index.py
│   ├── inspect_sample.py
│   └── export_dataset.py
└── tests/
    ├── fixtures/
    └── test_*.py

project/raw_crawl/             # gitignored
project/artifacts/             # gitignored
```

**Structure Decision**: One host package under `project/src/halo_frugal/`, with one script per operator command. The package does not import `halo`. Tests are unittest modules so they run without adding a test dependency to Halo.

## Complexity Tracking

No constitution violation. The table stays empty.

## Post-design re-check

The Phase 1 artifacts keep the same boundary. The record schema, the CLI contract, and the Firecrawl contract are the public surface. The data model stores pages and rows as files under the two gitignored trees. The quickstart runs unittest and a fixture pilot. No artifact requires a Halo import, a lockfile edit, or a committed secret.

Research decisions that the design relies on are in [research.md](research.md). The record fields are in [data-model.md](data-model.md) and [contracts/record.schema.json](contracts/record.schema.json).
