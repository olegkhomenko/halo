---
description: "Task list for the documentation dataset pipeline, the programmatic eval, and the model-decision gate"
---

# Tasks: Documentation dataset pipeline

**Input**: Design documents from `/specs/001-docs-dataset-pipeline/`

**Prerequisites**: plan.md, spec.md, research.md, research-eval-model-selection.md, data-model.md, contracts/, quickstart.md

**Tests**: Included. plan.md requires `python -m unittest discover -s project/tests` with fixtures and fakes. No live Firecrawl, writer, Hub, or GPU call in tests.

**Organization**: Phases follow user-story priority. The first thing to run on the network is the pilot, before the model gate and before the full matrix.

## First run

Finish Phase 1, Phase 2, User Story 1, and the pilot tasks in User Story 2. Then run, from the repo root, with `FIRECRAWL_API_KEY` and the Nebius writer variables set:

```bash
python project/scripts/crawl_matrix.py --pilot
python project/scripts/generate_dataset.py --pilot
```

That is vLLM (`https://docs.vllm.ai`), Stripe (`https://docs.stripe.com`), and DuckDB (`https://duckdb.org/docs`): 40 scraped pages and 20 verified rows each, under `project/artifacts/pilot/`. It does not wait for the model gate and it does not write the published splits.

After the pilot looks right, build the scorer (User Story 7) and run the model gate (User Story 8). Generate the published train, validation, and test splits only after that gate locks a Hub id.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label. Setup, Foundational, and Polish have none.
- Every task names a file path.

## Path conventions

- Pipeline code: `project/src/halo_frugal/`
- Commands: `project/scripts/`
- Tests: `project/tests/`
- Gitignored outputs: `project/raw_crawl/`, `project/artifacts/`
- Halo core stays untouched: `halo/`, `scripts/`, `examples/`, `pyproject.toml`, `uv.lock`

## Phase 1: Setup

**Purpose**: Ignore generated trees and land the package the pilot imports.

- [X] T001 Add `project/raw_crawl/` and `project/artifacts/` to `.gitignore` so FR-005 holds before any crawl
- [X] T002 Create `project/src/halo_frugal/__init__.py`, `project/scripts/`, `project/tests/fixtures/`, and `project/configs/` per the source tree in `specs/001-docs-dataset-pipeline/plan.md`
- [X] T003 [P] Write the 28-slot matrix in `project/sites.json`, including `pilot_sites` `vllm`, `stripe`, and `duckdb`, from the site table in `specs/001-docs-dataset-pipeline/spec.md` and `Site slot.domain`, `Site slot.site`, `Site slot.split`, `Site slot.root_url`, `Site slot.backup_url`, `Site slot.page_limit`, `Site slot.include_prefixes`, and `Site slot.extra_exclude_segments` in `specs/001-docs-dataset-pipeline/data-model.md`

---

## Phase 2: Foundational

**Purpose**: Types, matrix loader, and local lookup shared by every story. No story starts before this checkpoint.

- [X] T004 Implement page, manifest, and question-record types in `project/src/halo_frugal/schema.py` to match `specs/001-docs-dataset-pipeline/contracts/record.schema.json` and these `specs/001-docs-dataset-pipeline/data-model.md` fields: `Saved page.url`, `Saved page.domain`, `Saved page.site`, `Saved page.status_code`, `Saved page.markdown`, `Saved page.kept`, `Saved page.drop_reason`, `Saved page.content_hash`, `Saved page.fetched_at`, `Crawl manifest.budget_credits`, `Crawl manifest.matrix_cap_credits`, `Crawl manifest.spent_credits`, `Crawl manifest.sites`, `Crawl manifest.pilot`, `Crawl manifest.writer_freeze`, `Crawl manifest.live_search`, `Question record.id`, `Question record.domain`, `Question record.site`, `Question record.split`, `Question record.question_type`, `Question record.question`, `Question record.answer`, `Question record.required_facts`, `Question record.gold_urls`, `Question record.gold_quotes`, `Question record.is_answerable`
- [X] T005 [P] Load and validate slots in `project/src/halo_frugal/sites.py`, including pilot selection and the backup rule, using `Site slot.domain`, `Site slot.site`, `Site slot.split`, `Site slot.root_url`, `Site slot.backup_url`, `Site slot.page_limit`, `Site slot.include_prefixes`, and `Site slot.extra_exclude_segments` from `specs/001-docs-dataset-pipeline/data-model.md`
- [X] T006 [P] Implement deterministic `search_docs` and `open_page` in `project/src/halo_frugal/index_store.py` for the `Page index` pieces `documents.json` and `bm25.json` in `specs/001-docs-dataset-pipeline/data-model.md`

**Checkpoint**: Schema, sites, and local lookup import on the host with no network.

---

## Phase 3: User Story 1 - Collect the 28-site corpus (Priority: P1)

**Goal**: Resume-safe Firecrawl map and path-filtered scrape, with `--pilot` as the first real run.

**Independent Test**: Run the collector on one fixture site, stop it, run it again, and confirm the second run adds only missing pages, the manifest counts match, and kept text still has headings, code, tables, and the page address.

### Implementation for User Story 1

- [X] T007 [P] [US1] Implement map, scrape, and the injectable transport in `project/src/halo_frugal/firecrawl_client.py` per `specs/001-docs-dataset-pipeline/contracts/firecrawl.md`
- [X] T008 [P] [US1] Implement cleaning in `project/src/halo_frugal/clean.py`, dropping pages by `Saved page.drop_reason` and keeping headings, code, tables, feature flags, and `Saved page.url` as `specs/001-docs-dataset-pipeline/data-model.md` defines
- [X] T009 [US1] Implement resume, the 3,400-credit cap, excluded-path skips, and backup substitution in `project/src/halo_frugal/collect.py`, writing `Crawl manifest.spent_credits`, `Crawl manifest.sites`, and `Crawl manifest.pilot` from `specs/001-docs-dataset-pipeline/data-model.md`
- [X] T010 [US1] Implement `python project/scripts/crawl_matrix.py` with `--pilot` for `vllm`, `stripe`, and `duckdb` per `specs/001-docs-dataset-pipeline/contracts/cli.md`, writing `project/raw_crawl/` and refusing a fetch that would pass the cap
- [X] T011 [US1] Add fixture tests for the path filter, credit cap, resume, and backup rule in `project/tests/test_collect.py` using a fake transport and `project/tests/fixtures/`

**Checkpoint**: `python project/scripts/crawl_matrix.py --pilot` is the first Firecrawl run. Published matrix collection can wait.

---

## Phase 4: User Story 2 - Write grounded questions for each site (Priority: P1)

**Goal**: Verified rows. Pilot rows are written now. Published train, validation, and test rows stay refused until User Story 8 locks a model.

**Independent Test**: Generate records for one fixture train site and confirm each answerable quote is on its own page, every required fact appears in at least one quote, the split is `train`, and the four type shares sit within 5 percentage points of the targets.

### Implementation for User Story 2

- [X] T012 [US2] Implement the quotation and abstention checks in `project/src/halo_frugal/verify.py` for `Question record.gold_quotes`, `Question record.required_facts`, `Question record.gold_urls`, and `Question record.is_answerable` in `specs/001-docs-dataset-pipeline/data-model.md`
- [X] T013 [US2] Implement the writer client, the cache, and the per-site quotas in `project/src/halo_frugal/generate.py`, using the `Writer cache` key rules in `specs/001-docs-dataset-pipeline/data-model.md`, and refuse published `train`, `val`, and `test` output until a locked model-gate decision exists
- [X] T014 [US2] Implement `python project/scripts/generate_dataset.py --pilot` per `specs/001-docs-dataset-pipeline/contracts/cli.md` so the three pilot sites write 20 rows each under `project/artifacts/pilot/` and do not write `project/artifacts/dataset/train.jsonl`
- [X] T015 [US2] Add fixture tests for quotas, quote rejection, abstention rejection, cache hits, and the published-split refusal in `project/tests/test_generate.py`
- [ ] T016 [US2] Implement published-split generation in `project/scripts/generate_dataset.py` for `train`, `val`, and `test`, requiring `Crawl manifest.writer_freeze` from `specs/001-docs-dataset-pipeline/data-model.md` and the locked Hub id from User Story 8. Do not run this command before that lock

**Checkpoint**: `python project/scripts/generate_dataset.py --pilot` is the first Nebius writer run. Stop there and inspect the 60 pilot rows before the full matrix.

---

## Phase 5: User Story 3 - Prove the rows are clean enough to judge (Priority: P1)

**Goal**: Near-duplicate removal and the 100-row inspection report.

**Independent Test**: Run the quotation check, the duplicate check, and the 100-row report on a fixture dataset and confirm each writes a pass or a named failure.

### Implementation for User Story 3

- [ ] T017 [US3] Add cross-split near-duplicate removal at Jaccard 0.8 to `project/src/halo_frugal/verify.py`, keeping the more held-out split and recording removals, per the cross-entity rules in `specs/001-docs-dataset-pipeline/data-model.md`
- [ ] T018 [US3] Implement `python project/scripts/inspect_sample.py` to write `project/artifacts/reports/inspect-<seed>.md` per `specs/001-docs-dataset-pipeline/contracts/cli.md` and the `Inspection report` section of `specs/001-docs-dataset-pipeline/data-model.md`
- [ ] T019 [US3] Add fixture tests for a named quote failure, a cross-split removal, and the 100-row sample in `project/tests/test_verify.py`

**Checkpoint**: Quotation, duplicate, and sample gates fail by naming the record id.

---

## Phase 6: User Story 7 - Score a checkpoint with one programmatic command (Priority: P1)

**Goal**: One seeded command scores the seven-site test split from the local index. No network, no API key, same numbers on a repeat, runnable when Halo's tree is `base_commit`.

**Independent Test**: Run the command twice on a fixture test index and a stand-in completer with the same seed, and confirm the primary metric block matches and the run opens no socket.

### Implementation for User Story 7

- [ ] T020 [P] [US7] Implement exact or normalized match, required-facts coverage, verbatim `gold_quotes` precision, abstention accuracy, and cost aggregates in `project/src/halo_frugal/eval_score.py` for FR-037 in `specs/001-docs-dataset-pipeline/spec.md`
- [ ] T021 [P] [US7] Implement the search and open tool loop in `project/src/halo_frugal/eval_agent.py`, counting `total_tokens`, `tool_calls`, and `wall_time_s`, reading only `project/src/halo_frugal/index_store.py`, and treating an unparsed call as malformed
- [ ] T022 [US7] Implement `python project/scripts/eval_model.py` per the eval command in `specs/001-docs-dataset-pipeline/plan.md`, scoring only `project/artifacts/dataset/test.jsonl` against `project/artifacts/index/test`, with `--secondary-judge` off by default and refused when it points at the writer endpoint
- [ ] T023 [US7] Add fixture tests for repeatability, train-split refusal, network refusal, citation precision, and abstention accuracy in `project/tests/test_eval.py`
- [ ] T024 [US7] Add the `Eval report` entity to `specs/001-docs-dataset-pipeline/data-model.md` and document `eval_model.py` in `specs/001-docs-dataset-pipeline/contracts/cli.md`

**Checkpoint**: The command is what `finetune.eval_command` will name. `finetune.eval_data` is the exported test split, not the fresh-site file.

---

## Phase 7: User Story 8 - Lock the base model before the full dataset (Priority: P1)

**Goal**: Zero-shot both instruct checkpoints on a 20-row held-out sample, pick by tool-format reliability and headroom, then pass a five-minute Halo smoke before any edit to `extra.model`.

**Independent Test**: Run the selector on two fixture reports, one with malformed tool calls and one with clean calls and room to cut cost, and confirm only the second can win and that a missing smoke leaves the model id unset.

### Implementation for User Story 8

- [ ] T025 [US8] Add the gate-sample site list and the 20-row quotas to `project/src/halo_frugal/sites.py` and `project/sites.json` per the model-gate assumption in `specs/001-docs-dataset-pipeline/spec.md` (at least two test sites, page cap 20, quotas 7, 6, 5, and 2)
- [ ] T026 [US8] Implement reliability and headroom selection in `project/src/halo_frugal/model_gate.py`: well-formed `search_docs` and `open_page` calls, room to raise accuracy and abstention, and room for a 40–60% cut in tool calls and tokens. A higher raw score with broken calls loses. Write `project/artifacts/model_gate/decision.json` and exit non-zero when neither candidate qualifies
- [ ] T027 [P] [US8] Add `project/configs/smoke-qwen3-4b.yaml` using only keys declared at `base_commit`, following `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`, instruct mode with thinking off, `--report_to=none`, and a step cap that finishes within five minutes after weights are local
- [ ] T028 [P] [US8] Add `project/configs/smoke-qwen3.5-4b.yaml` for `Qwen/Qwen3.5-4B` with FSDP2 or single-GPU LoRA, not tensor parallel, thinking off, and the same five-minute step cap. A Hopper load-time warning is not a failure. An error, an out-of-memory, or no completed step is a failure
- [ ] T029 [US8] Implement `python project/scripts/run_model_gate.py` to collect the sample, run `project/scripts/eval_model.py` on `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, record the smoke verdict, and leave `competition/submission.yaml` and `competition/SUBMISSION.md` unchanged
- [ ] T030 [US8] Add fixture tests for a malformed-call loss, a no-headroom loss, a smoke failure that does not lock, and question overlap with train that refuses the sample in `project/tests/test_model_gate.py`
- [ ] T031 [US8] Add the `Model-gate sample` and `Model-gate decision` entities to `specs/001-docs-dataset-pipeline/data-model.md`

**Checkpoint**: Do not edit `extra.model` or the Model line in this feature's tasks. After a real smoke passes, the participant locks both fields in one later commit. Only then is T016 run.

---

## Phase 8: User Story 4 - Generate a fresh eval from a new site (Priority: P2)

**Goal**: The judges' fresh-items command. This is not `finetune.eval_data`.

**Independent Test**: Run `generate_fresh_eval.py` on one fixture address outside the matrix with a page limit of 10 and confirm split `fresh`, the same quotation and duplicate checks, and a resume that does not request saved pages again.

### Implementation for User Story 4

- [ ] T032 [US4] Implement `python project/scripts/generate_fresh_eval.py` per `specs/001-docs-dataset-pipeline/contracts/cli.md`, refusing matrix roots including `https://docs.ollama.com`, writing `fresh` rows, and leaving train, val, and test files unchanged
- [ ] T033 [US4] Add fixture tests for a matrix-root refusal, a fresh-row duplicate that does not rewrite train, and resume in `project/tests/test_fresh.py`

**Checkpoint**: Fresh rows pass the same gates and stay off the public eval set.

---

## Phase 9: User Story 5 - Look up a saved page without spending credits (Priority: P2)

**Goal**: Same query, same order, and live search off unless asked.

**Independent Test**: Build the index for one split, run the same query twice, open the first result, and confirm the addresses match and the opened text is the cleaned page.

### Implementation for User Story 5

- [ ] T034 [US5] Add the hybrid ranker to `project/src/halo_frugal/index_store.py` for the `Page index` piece `hybrid.json` in `specs/001-docs-dataset-pipeline/data-model.md`, keeping order stable for a fixed corpus and query
- [ ] T035 [US5] Implement `python project/scripts/build_index.py` per `specs/001-docs-dataset-pipeline/contracts/cli.md` for `train`, `val`, `test`, and `fresh`
- [ ] T036 [US5] Record a live-search hold on `Crawl manifest.live_search` in `specs/001-docs-dataset-pipeline/data-model.md` from `project/src/halo_frugal/collect.py` before `POST /v2/search`, and keep that path off unless the run turns it on
- [ ] T037 [US5] Add fixture tests for stable ordering, a missing address, and a live call that is refused while the flag is off in `project/tests/test_index.py`

**Checkpoint**: A judge rerun can search and open saved pages without spending credits.

---

## Phase 10: User Story 6 - Export the dataset for review (Priority: P3)

**Goal**: Private Hub repo and a dataset card. Public only when the participant says so.

**Independent Test**: Export a fixture dataset through a fake Hub client and confirm the card names the competition, the sites, the splits, and the record fields, and that a failed gate uploads nothing.

### Implementation for User Story 6

- [ ] T038 [US6] Implement the private upload and the dataset card in `project/src/halo_frugal/export_hub.py`, naming the locked Hub id once it exists, and stating the dataset is for the White Circle Halo Competition
- [ ] T039 [US6] Implement `python project/scripts/export_dataset.py` per `specs/001-docs-dataset-pipeline/contracts/cli.md`, refusing when the quotation, duplicate, or row-count gate fails, and skipping `project/artifacts/pilot/`
- [ ] T040 [US6] Add fixture tests for a refused gate, a private upload, and card fields in `project/tests/test_export.py`

**Checkpoint**: Export stays private. `finetune.eval_data` can point at the test split only after this upload exists.

---

## Phase 11: Polish

**Purpose**: Docs match the commands, and the host test suite is green.

- [ ] T041 [P] Update `specs/001-docs-dataset-pipeline/quickstart.md` so the first commands are the vLLM, Stripe, and DuckDB pilot, followed by the model gate, with published generation after the lock
- [ ] T042 [P] Re-read `specs/001-docs-dataset-pipeline/checklists/requirements.md` and keep every box checked after the doc edits from T024, T031, and T041
- [ ] T043 Run `python -m unittest discover -s project/tests` and confirm the diff does not touch `halo/`, `scripts/`, `examples/`, `pyproject.toml`, or `uv.lock`

---

## Dependencies & Execution Order

### Phase Dependencies

- Setup (Phase 1): no dependencies.
- Foundational (Phase 2): depends on Setup. Blocks every story.
- User stories: depend on Foundational. Priority order is US1, US2, US3, US7, US8, then US4, US5, US6.
- Polish: after the stories that are in scope for the current slice.

### User Story Dependencies

- US1 (P1): starts after Foundational. First network run is `--pilot` crawl.
- US2 (P1): pilot generation starts after US1's pilot crawl. T016, the published splits, waits for US8.
- US3 (P1): starts after the quote checks in US2. The pilot rows are enough to test it.
- US7 (P1): starts after Foundational (T006). The real test-split score waits for T016. Fixture tests do not.
- US8 (P1): starts after US7 and after a small test-site crawl from US1. Blocks T016 and any edit to `extra.model`.
- US4 (P2): starts after US3's duplicate check. Does not replace the test-split eval.
- US5 (P2): extends T006. US7's agent can use the BM25 index before hybrid lands.
- US6 (P3): starts after US3 and the published splits from T016.

### Within Each User Story

- Types and clients before the script that calls them.
- The script before the fixture test that imports it.
- Pilot commands before full-matrix commands.

### Parallel Opportunities

- T001, T002, and T003 can run together.
- T005 and T006 can run together after T004.
- T007 and T008 can run together.
- T020 and T021 can run together.
- T027 and T028 can run together.
- T041 and T042 can run together.

---

## Parallel Example: User Story 1

```bash
# Client and cleaner touch different files:
Task: "Implement map and scrape in project/src/halo_frugal/firecrawl_client.py"
Task: "Implement cleaning in project/src/halo_frugal/clean.py"
```

## Parallel Example: User Story 8

```bash
# The two smoke configs are independent:
Task: "Add project/configs/smoke-qwen3-4b.yaml"
Task: "Add project/configs/smoke-qwen3.5-4b.yaml"
```

---

## Implementation Strategy

### First slice (pilot)

1. Finish Phase 1 and Phase 2.
2. Finish User Story 1 through `crawl_matrix.py --pilot`.
3. Finish User Story 2 through `generate_dataset.py --pilot`.
4. Stop and read the 60 rows before spending the rest of the credits.

### Then the gate

1. Finish the scorer (User Story 7) on fixtures.
2. Run the model gate (User Story 8) on the 20-row test-site sample.
3. Smoke the winner for five minutes on unmodified Halo.
4. Lock `extra.model` and the Model line only in a later commit the participant asks for.

### Then the published dataset

1. Freeze the writer settings for that instruct template with thinking off.
2. Run T016 for train, val, and test.
3. Score the test split with `eval_model.py`. Keep `generate_fresh_eval.py` for the judges' fresh items.

### MVP scope

The MVP is the pilot: T001 through T015, then the two commands in "First run". User Story 1's crawl plus the pilot half of User Story 2 is enough to inspect real pages and real questions.

---

## Notes

- [P] tasks use different files and do not need an unfinished task.
- The model line already in `competition/SUBMISSION.md` is provisional. T029 must not change it.
- Full training, rewards, and a Gemma 4 submission are out of scope.
