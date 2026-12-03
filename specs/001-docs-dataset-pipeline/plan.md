# Implementation Plan: Documentation dataset pipeline

**Branch**: `work` | **Date**: 2026-12-03 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-docs-dataset-pipeline/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command; its definition describes the execution workflow.

## Summary

Build a host-side pipeline that collects the 28-site documentation matrix, cleans it, and writes grounded question records for a later Halo GRPO run. Discovery is a Firecrawl `map` call. Page fetch is a path-filtered Firecrawl `scrape`. Records use `gold_quotes` as a list of `{url, quote}` pairs. The first runnable slice is `--pilot` on vLLM, Stripe, and DuckDB: 40 scraped pages and 20 verified rows each. A primary site with fewer than 30 cleaned pages can be replaced by one configured backup.

The public eval set is the seven held-out test sites, one per domain, written as the published test split. `finetune.eval_data` names that split. `generate_fresh_eval.py` stays the judges' fresh-items command and is not that eval set. One seeded command scores a checkpoint from the local test index with programmatic metrics only. A second-opinion model scorer stays off unless asked for, and then stays secondary.

Before the published splits are generated, the same scorer runs with no training on `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, instruct mode, thinking off, on a 20-row held-out sample. The winner needs clean tool-call parses and room to raise accuracy and abstention while cutting tool calls and tokens by 40–60%. A five-minute Halo smoke on that winner, one optimizer step on unmodified Halo, has to pass before `extra.model` and the Model line are locked. The model line already in the submission files stays provisional until then. `--pilot` does not wait for the lock.

All pipeline code lives under `project/src/halo_frugal/`. Commands live under `project/scripts/`. Halo's package, trainers, examples, and lockfile stay untouched. The first implementation change adds `project/raw_crawl/` and `project/artifacts/` to `.gitignore`.

## Technical Context

**Language/Version**: Python 3.12, standard library for collection, cleaning, checks, the local index, and the programmatic scorer. The host runs the pipeline. The Halo image is required only for the five-minute smoke and for scoring a real checkpoint. Unit tests run on the host.

**Primary Dependencies**: Firecrawl HTTP API (`POST /v2/map`, `POST /v2/scrape`, optional `POST /v2/search`). An OpenAI-compatible chat endpoint for the question writer (Nebius Token Factory or OpenRouter). `huggingface_hub` only for the export command. Checkpoint scoring uses libraries already present in the Halo image (no install). No dependency is added to Halo's `pyproject.toml` or `uv.lock`.

**Storage**: JSON and JSONL files. Raw pages and the manifest under `project/raw_crawl/` (gitignored). Datasets, pilot output, the model-gate sample, eval reports, writer cache, indexes, and reports under `project/artifacts/` (gitignored). Versioned inputs are `project/sites.json`, smoke configs under `project/configs/`, and the `project/` package.

**Testing**: `python -m unittest discover -s project/tests` on the host. Tests use saved fixtures, a fake HTTP transport, and a fake completer. They do not call Firecrawl, the writer, the Hub, or a GPU.

**Target Platform**: The participant's machine for collection, generation, and fixture tests. The five-minute smoke and a real eval run on one GPU node inside the Halo image, with Halo's tree at `base_commit`. This plan does not start the full training run.

**Performance Goals**: A resumed site spends zero credits on pages already saved. A pilot of three sites finishes on a few hundred credits. The full matrix stays at or under 3,400 credits. Index lookup for a fixed corpus returns the same order on every run. The eval command is deterministic for a fixed seed and checkpoint. The smoke completes one optimizer step within five minutes after the weights are local.

**Constraints**: 10,000 Firecrawl credits total. Matrix cap 3,400, including map credits and any backup that is fetched. One map call costs 1 credit. One markdown scrape costs 1 credit. Credential and writer keys stay in the environment. The eval command reads no API key and opens no network connection. No Halo core edit. No secret in the repo. Published train, validation, and test rows are generated only after the model gate locks a winner and the writer settings for that instruct template are frozen. `--pilot` may run before the lock. The model id is written only after the smoke passes.

**Scale/Scope**: 7 domains, 28 published slots, about 110 scraped pages per site, 2,520 train rows, 490 validation rows, and 490 test rows at the default quotas. Pilot: 3 train sites (vLLM, Stripe, DuckDB), 40 scraped pages, 20 rows each. Model-gate sample: 20 verified rows from at least two test sites, page cap 20 each. Public eval: the full test split.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

`.specify/memory/constitution.md` is still the unmodified Spec Kit template. It names no ratified principle, so it adds no gate.

These competition rules bind the plan anyway. Each one passes:

- Pipeline code, config, and tests sit under `project/`. `halo/`, `scripts/`, `examples/`, `pyproject.toml`, and `uv.lock` are not modified.
- `project/raw_crawl/` and `project/artifacts/` are gitignored. The first implementation change adds those two lines to `.gitignore`.
- The manifest and the dataset contain no API key. Keys are read from the environment. The eval command does not read a key at all.
- Question text, quotes, and checks are produced by the versioned scripts. Nothing in the dataset or the eval report addresses a reviewer or a judge.
- Numbers written into `competition/submission.yaml` wait until a run measures them. This plan records no measured result. `extra.model` stays at its current provisional value until the smoke passes.
- The public fresh-items command is `project/scripts/generate_fresh_eval.py`, invoked with the interpreter. The public eval command is separate and scores the test split.
- Smoke configs live under `project/configs/` and use only keys the config classes at `base_commit` already declare. Halo refuses an unknown key. The smoke calls an existing entry point through the interpreter and does not add a dependency.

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
└── tasks.md             # /speckit.tasks output
```

### Source Code (repository root)

```text
project/
├── sites.json                 # 28 slots, limits, exclude segments, optional backups
├── configs/
│   ├── smoke-qwen3-4b.yaml    # keys already declared at base_commit; shipped 4B LoRA shape
│   └── smoke-qwen3.5-4b.yaml  # FSDP2 or single-GPU LoRA; thinking off; no TP
├── src/halo_frugal/
│   ├── __init__.py
│   ├── schema.py              # record, page, manifest, eval report
│   ├── sites.py               # matrix, pilot selection, backup rule, gate-sample sites
│   ├── firecrawl_client.py    # map, scrape, optional search
│   ├── collect.py             # resume, credit cap, path filter
│   ├── clean.py               # status, language, boilerplate, dedup
│   ├── generate.py            # writer client, cache, quotas, gate-before-publish
│   ├── verify.py              # quotes, MinHash, inspection report
│   ├── index_store.py         # BM25 and hybrid lookup
│   ├── eval_score.py          # programmatic metrics, no network
│   ├── eval_agent.py          # search/open tool loop over the local index
│   ├── model_gate.py          # reliability, headroom, smoke verdict
│   └── export_hub.py          # private Hub upload and dataset card
├── scripts/
│   ├── crawl_matrix.py
│   ├── generate_dataset.py
│   ├── generate_fresh_eval.py
│   ├── build_index.py
│   ├── inspect_sample.py
│   ├── eval_model.py          # finetune.eval_command
│   ├── run_model_gate.py
│   └── export_dataset.py
└── tests/
    ├── fixtures/
    └── test_*.py

project/raw_crawl/             # gitignored
project/artifacts/             # gitignored
    pilot/
    model_gate/                # 20-row sample, two zero-shot reports, decision
    dataset/test.jsonl         # public eval rows, after the lock
    eval/                      # primary metric blocks
```

**Structure Decision**: One host package under `project/src/halo_frugal/`, with one script per operator command. The package does not import `halo`. Tests are unittest modules so they run without adding a test dependency to Halo. Smoke configs are data, not a fork of Halo's examples.

## Complexity Tracking

No constitution violation. The table stays empty.

## Eval command

`python project/scripts/eval_model.py --split test --index project/artifacts/index/test --rows project/artifacts/dataset/test.jsonl --checkpoint <path-or-hub-id> --seed 0`

The process loads the checkpoint with the image's existing stack, renders the instruct template with thinking off, and handles two tools against `index_store`: `search_docs` and `open_page`. It never opens a socket and never reads `FIRECRAWL_API_KEY`, `WRITER_API_KEY`, or `HF_TOKEN`. A second run with the same seed, rows, index, and checkpoint reprints the same primary block.

Primary block, one row per task and one aggregate:

- `exact_parameter`: exact match after stripping case and surrounding whitespace.
- `multi_hop`: share of `required_facts` present in the answer.
- citation precision: share of answerable `gold_quotes` entries whose `quote` is an exact substring of the cited page. This is the same check as `verify.py`.
- abstention accuracy: share of unanswerable rows whose answer refuses and does not state the missing fact.
- cost: `total_tokens`, `tool_calls`, `wall_time_s` per task, plus the quality-versus-cost pairs. A worse trained checkpoint is still written.

`finetune.eval_command` is that command with the interpreter. `finetune.eval_data` is the Hub address of the test split once the participant exports it. Until then the local file is `project/artifacts/dataset/test.jsonl`. The optional second-opinion scorer is `--secondary-judge`, off by default, written to a separate labeled file, and refused when its endpoint equals the writer endpoint.

The same command scores the unmodified Hub base and the trained checkpoint. It does not import `halo`, so a tree whose Halo files match `base_commit` still runs it.

## Model-decision gate

`python project/scripts/run_model_gate.py --seed 0` collects the gate sample if needed, builds its index, and runs `eval_model.py` once per candidate:

- `Qwen/Qwen3-4B`
- `Qwen/Qwen3.5-4B`

Both use the instruct checkpoint and a render with thinking off. Reports land in `project/artifacts/model_gate/`. The selector in `model_gate.py` picks the candidate whose tool calls parse to `search_docs` or `open_page` more often, and whose zero-shot accuracy, abstention, and cost still leave a 40–60% cut in tool calls and tokens as a real target. A higher quality score with malformed calls loses. A model already too cheap or too accurate to move loses on headroom. If neither passes both tests, the script writes a refusal and exits non-zero. It does not edit `competition/submission.yaml`.

The smoke runs only for the winner, through the existing SFT entry point, on `project/configs/smoke-<model>.yaml`, with `--report_to=none` and a step cap that finishes inside five minutes after weights are local. The Qwen3-4B file follows `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` and only uses keys that file's config class already declares. The Qwen3.5-4B file uses FSDP2 or single-GPU LoRA, not tensor parallel: three of the four layer kinds are linear attention and do not shard under tensor parallel. On Hopper the family's gated-delta backward is the workaround Halo already applies at load; the smoke still has to complete a step, and a load-time warning is not a failure by itself. An error, an out-of-memory, or a missing step fails the smoke. The other candidate is smoked only if the first smoke fails and that other candidate also passed reliability and headroom.

Locking the id is a later commit the participant asks for. That commit sets `extra.model` and the Model line in `competition/SUBMISSION.md` together. This plan does not make that edit.

## Order of work

1. Ignore `project/raw_crawl/` and `project/artifacts/`. Add the package skeleton.
2. Run `--pilot` for vLLM, Stripe, and DuckDB as soon as collect, clean, and generate work. That is the first Firecrawl and Nebius run. It does not wait for the model gate.
3. Add the scorer and run the model gate on the small test-site sample.
4. Smoke the winner for five minutes. Stop there until the participant locks the Hub id.
5. Freeze the writer settings for that template and generate the published splits. The test split is the public eval set.
6. Export and the fresh-site command stay as already specified. Full Halo training stays out of this feature.

## Post-design re-check

The Phase 1 artifacts keep the same boundary. The record schema, the CLI contract, and the Firecrawl contract are the public surface. The data model stores pages and rows as files under the two gitignored trees. Eval reports and the gate sample use those same trees. The quickstart runs unittest and a fixture pilot. No artifact requires a Halo import, a lockfile edit, or a committed secret. The smoke is the one Halo launch, and it uses a config under `project/configs/` plus an entry point that already exists at `base_commit`.

Research decisions that the design relies on are in [research.md](research.md). The eval metrics and the two-model gate are the decisions in [research-eval-model-selection.md](research-eval-model-selection.md), with the public eval set fixed as the seven test sites rather than a site outside the matrix. The record fields are in [data-model.md](data-model.md) and [contracts/record.schema.json](contracts/record.schema.json).
