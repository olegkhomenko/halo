# Tasks: Finalize the documentation dataset

**Feature**: `specs/003-finalize-docs-dataset` | **Branch**: `work` | **Generated**: 2026-12-08
**Inputs**: `spec.md` (US1–US4), `plan.md`, `data-model.md`, `contracts/finalization.md`, `research.md`, `quickstart.md`

The saved primary crawl supplies the eligible sites. The Render and Pytest backups represent different documentation and stay outside the named splits. The 160 training questions, 11 SGLang validation questions, and 20 TGI/Ray model-choice questions are protected inputs.

## Phase 1: Setup

- [X] T001 Verify the freeze hashes in `data-model.md`, including the original SGLang corpus.
- [X] T002 Build the 28-site inventory from the saved primary and backup pages and `project/sites.json` in the release scratch directory.
- [X] T003 Record the six excluded training sites in the inventory. Count Render and Pytest pages as excluded backups for Fly.io and Pydantic.

## Phase 2: Foundational (blocking)

- [X] T004 Filter Markdown twins and known error pages before spending the page cap in the finalization collection profile.
- [X] T005 Add the seed-stable finalization writer with the 7/6/5/2 mix, quotation checks, surplus candidates, and shortfall records.
- [X] T006 Add `project/scripts/finalize_dataset.py` for per-site assembly, quotation checks, cross-split deduplication, and the release manifest.
- [X] T007 Load the frozen base and PEFT adapter on the real evaluator path. Return bounded page passages, verify observed citations, and save per-row outcomes and denominators. Verified with the paired Modal H100 pilot.
- [X] T008 Add and run CPU fixture tests for collector filters, quota shortfall, cross-split leakage, export gates, and evaluator strata.

## Phase 3: User Story 1 — Freeze the training set [US1]

- [X] T009 [US1] Freeze `train.jsonl` at 160 rows. Verify the protected hash and reject training inputs outside the eight sites.
- [X] T010 [US1] Verify with collector fixtures that a resumed run skips saved addresses. Reuse the saved pages for finalization.

## Phase 4: User Story 2 — Validation set [US2]

- [X] T011 [US2] Run the writer on the eligible validation sites with the finalization profile and seed 0.
- [X] T012 [US2] Preserve SGLang's 11 accepted rows and represent its absent abstention stratum as null.
- [X] T013 [US2] Run quotation and near-duplicate gates on the validation draft against protected questions.
- [X] T014 [US2] Report shortfalls for Fly.io and Polars in the draft inventory. Include four new qualifying sites for 91 validation rows total.

## Phase 5: User Story 3 — Public score set [US3]

- [ ] T015 [US3] Generate candidates from Adyen, Qdrant, PostHog, Convex, and qualifying Pydantic primary docs. Record a Pydantic shortfall if its own eligible corpus is below the page floor. Use the same frozen writer policy for all five sites.
- [ ] T016 [US3] Keep the 20 tgi+ray model-choice rows out of train, validation, and public score — `project/artifacts/model_gate/sample.jsonl`
- [ ] T017 [US3] Run the same gates on the public-score draft; exclude short sites with named shortfall — `project/scripts/finalize_dataset.py`
- [ ] T018 [US3] Build the public scorer report: exact-parameter, multi-hop, abstention, citation reported separately for base vs trained, no blended headline, denominators shown — `project/scripts/eval_model.py`, `project/scripts/render_eval_report.py`

## Phase 6: User Story 4 — Inventory and final gates [US4]

- [ ] T019 [US4] Finalize inventory: all 28 sites accounted for with split, page count, question count or exclusion reason — `project/artifacts/inventory.json`
- [ ] T020 [US4] Final cross-split check: zero exact/near copies among finalized train, validation, public score — `project/scripts/finalize_dataset.py`
- [ ] T021 [US4] Final quotation check on every accepted row; name any failing record id and block finalization — `project/scripts/finalize_dataset.py`

## Phase 7: Polish — score, select, package

- [ ] T022 Score base `Qwen/Qwen3-4B-Instruct-2507` (pin `cdbee75f17c01a7cc42f958dc650907174af0554`) vs candidate adapters on the validation set, seed 0; nominate adapter by mean of exact/multi-hop/abstention, tie-break on citation then tokens, prefer eight-site SFT on full tie — `project/scripts/eval_model.py`
- [ ] T023 Run the public comparison (base vs nominated adapter, 3 seeds) on the public score set only; record every point including regressions — `project/artifacts/eval/`
- [ ] T024 Align `competition/submission.yaml` `extra.model` and `competition/SUBMISSION.md` Model line to `Qwen/Qwen3-4B-Instruct-2507`; fill title, description, result, finetune.*, run.* — `competition/submission.yaml`, `competition/SUBMISSION.md`
- [ ] T025 Force-add key eval reports under `artifacts` paths (`git add -f`), scan repo for secrets, attach redacted trajectories — `competition/submission.yaml`
- [ ] T026 Verify the release bundle and source rights, stage revision-pinned Hub assets, and rehearse a token-free base and adapter rerun in the public Halo image. Publish only with participant authorization.

## Dependencies

US1 → US2 → US3 → US4 → Polish. T004–T008 (foundational) block all story phases. Validation scoring (T022) must precede the public run (T023) so test sites are spent once.

## Parallel opportunities

- T011 and T015 can run as two writer batches (different sites, no shared state)
- T002/T003 (inventory/exclusions) parallel with T004–T008
- Prepare packaging while T023 runs. Fill result fields only after the paired reports are verified.

## MVP scope

US1 + US2 with one new validation site (ruff) passing gates, per `quickstart.md`.
