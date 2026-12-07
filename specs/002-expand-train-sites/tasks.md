# Tasks: Expand the training sites

**Input**: Design documents from `specs/002-expand-train-sites/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/cli.md, quickstart.md

**Tests**: The plan asks for two host unit tests. No other tests.

**Organization**: Tasks follow the three user stories in spec.md.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: User story label. Setup and foundational tasks have none.

## Path Conventions

Scripts and tests stay under `project/scripts/` and `project/tests/`. Slice outputs stay under `project/artifacts/slice/` and `project/artifacts/eval/slice/`.

## Phase 1: Setup

**Purpose**: Keep slice files out of git. No new package.

- [x] T001 Confirm `.gitignore` already ignores `project/artifacts/` and `project/raw_crawl/`, so `project/artifacts/slice/` needs no new ignore rule

---

## Phase 2: Foundational

**Purpose**: The page cap and the named-site writer. Both stories use them.

**Critical**: No story work starts until this phase is done.

- [x] T002 [P] Add a host test that `--page-limit 40` overrides the slot limit in `project/tests/test_collect.py`
- [x] T003 [P] Add a host test that `--sites` writes `project/artifacts/slice/<site>.jsonl` through a fake writer, uses the pilot quotas, and does not write `project/artifacts/dataset/train.jsonl`, in `project/tests/test_generate.py`
- [x] T004 Implement `--page-limit` in `project/scripts/crawl_matrix.py` and pass it to `collect_matrix`, for the 40-page cap under Saved site in `specs/002-expand-train-sites/data-model.md`
- [x] T005 [P] Omit writer-input pages whose path has a segment `reference`, `api`, `_modules`, or `generated` in `project/src/halo_frugal/generate.py`, for those path segments under Saved site in `specs/002-expand-train-sites/data-model.md`
- [x] T006 Add `--sites` to `project/scripts/generate_dataset.py`: call `generate_site` with prompt version `slice-1` and the pilot quotas, write `project/artifacts/slice/<site>.jsonl`, and on a shortfall write `project/artifacts/slice/shortfall.json` and exit non-zero. Keep the Training question mix, the 40-character exact quotation, and the empty refusal quotations defined under Training question in `specs/002-expand-train-sites/data-model.md`

**Checkpoint**: `python3 -m unittest project.tests.test_collect project.tests.test_generate` passes. `--pilot` and `--splits` behave as before.

---

## Phase 3: User Story 1 - Add four training sites (Priority: P1)

**Goal**: Modal, FastAPI, uv, and Firecrawl each have 20 accepted questions from at most 40 pages.

**Independent Test**: Each of `project/artifacts/slice/modal.jsonl`, `fastapi.jsonl`, `uv.jsonl`, and `firecrawl.jsonl` has 20 lines in the mix 7, 6, 5, 2. A shortfall stops the slice.

- [x] T007 [US1] Collect Modal, FastAPI, uv, and Firecrawl with `python project/scripts/crawl_matrix.py --sites modal,fastapi,uv,firecrawl --page-limit 40`
- [x] T008 [US1] Write their questions with `python project/scripts/generate_dataset.py --sites modal,fastapi,uv,firecrawl --seed 0`
- [x] T009 [US1] If `project/artifacts/slice/shortfall.json` exists, stop and record the missing counts in `project/JOURNAL.md`. Do not train.

**Checkpoint**: Four slice files at 20 questions, or a named shortfall and no training run.

---

## Phase 4: User Story 2 - Score SGLang (Priority: P1)

**Goal**: One LoRA on the six training sites, then both assistants scored on SGLang.

**Independent Test**: `project/artifacts/eval/slice/` holds a base report and a trained report for the same SGLang questions and seed 0. Exact parameter, multi-hop, abstention, citation, tool calls, and tokens are present for both, including a score that fell.

- [x] T010 [US2] Cancelled. SGLang was collected and the writer returned 11 accepted rows in `project/artifacts/eval/slice/sglang.jsonl`. Do not write `project/artifacts/slice/sglang.jsonl` or spend another seed on the same pages.
- [x] T011 [US2] Done outside the task. A near-duplicate check of the 11 SGLang rows against the training rows and `project/artifacts/model_gate/sample.jsonl` omitted 0.
- [x] T012 [US2] Cancelled. Do not rebuild `project/artifacts/dataset/train.jsonl` from Modal and Firecrawl. The file on disk is the 160-row eight-site set named in the spec outcome.
- [x] T013 [US2] Done for that eight-site file. `prepare_sft_warmup.py` wrote 160 conversations. Do not rerun it unless the training file changes.
- [x] T014 [US2] Done on a different path. `project/scripts/run_modal_train.py` scores `project/artifacts/eval/slice/sglang.jsonl` and writes both reports under `project/artifacts/eval/slice/`.
- [x] T015 [US2] Done as the eight-site run, app `ap-z7y8RcD5SqW2w2dNqJkM56`. The two reports are kept. Do not start another 100-step run for this spec.

**Checkpoint**: Closed without the six-site train. The SGLang table is the eight-site comparison in the spec outcome.

---

## Phase 5: User Story 3 - Leave the judged sets untouched (Priority: P2)

**Goal**: The selection sample and the five reserved sites stay as they were. Nothing is published.

**Independent Test**: Those sites gained no new saved pages, and no public model or question set was created.

- [x] T016 [US3] The "pages only for five sites" check is void. Later crawls added Ollama, Cloudflare Workers, Paddle, Adapty, Amplitude, Supabase, and Neon. Text Generation Inference, Ray, Adyen, Pydantic, Qdrant, PostHog, and Convex stayed uncollected, and nothing was published.

**Checkpoint**: The reserved sites and the selection sample were not collected. The five-site page limit was not kept.

---

## Phase 6: Polish

**Purpose**: Show the numbers in the journal.

- [x] T017 Cancelled as a gate for this spec. The host tests stay available. They are not required before the next spec.
- [x] T018 Done. The eight-site base and trained scores, including the citation drop, are in `project/JOURNAL.md`.

---

## Dependencies & Execution Order

### Phase Dependencies

- Setup has no dependencies.
- Foundational depends on Setup and blocks every story.
- User Story 1 depends on Foundational.
- User Story 2 was closed on 2026-12-07 without four complete site files. Do not reopen T010–T015.
- User Story 3 is a check after the crawls in User Story 1 and User Story 2.
- Polish depends on the score reports from User Story 2.

### User Story Dependencies

- **User Story 1 (P1)**: Starts after Foundational. No dependency on the other stories.
- **User Story 2 (P1)**: SGLang collection uses the same flags, and training waits for the four training files. Do not crawl SGLang in parallel with the four-site crawl. Both spend the same credit budget.
- **User Story 3 (P2)**: Reads the crawl result. It changes no questions.

### Parallel Opportunities

- T002 and T003 touch different test files.
- T004 and T005 touch different source files, after their tests exist.
- T006 waits on T005.
- The live crawls do not run side by side.

---

## Parallel Example: Foundational

```bash
# Tests first, different files:
# T002 project/tests/test_collect.py
# T003 project/tests/test_generate.py

# Then the two source edits:
# T004 project/scripts/crawl_matrix.py
# T005 project/src/halo_frugal/generate.py
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Finish Setup and Foundational.
2. Collect and write the four training sites.
3. Stop. Four files of 20 questions, or a shortfall, is the MVP. Do not train yet.

### Incremental Delivery

1. Foundational flags and the two host tests.
2. User Story 1 questions.
3. User Story 2 train and SGLang score.
4. User Story 3 confirms the reserved sites were left alone.
5. Journal the scores.

---

## Notes

- Do not call `generate_published`.
- Do not recrawl vLLM, Stripe, DuckDB, Text Generation Inference, or Ray.
- The White Circle judge stays off.
- Commit after Foundational, after the four site files exist, and after the SGLang reports exist.
