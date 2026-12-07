# Implementation Plan: Expand the training sites

**Branch**: `work` | **Date**: 2026-12-04 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/002-expand-train-sites/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command; its definition describes the execution workflow.

## Summary

Closed on 2026-12-07. The plan below was the original slice. The run that shipped is the outcome in [spec.md](spec.md): a 160-row eight-site LoRA, scored on 11 SGLang rows, with citation down and exact match unchanged. Do not execute the six-site train from this plan.

No new package. `crawl_matrix.py` gains a page cap flag. `generate_dataset.py` gains a named-site mode that calls `generate_site` and writes `project/artifacts/slice/`. Training and scoring reuse `prepare_sft_warmup.py` and the Modal SFT path from the 2026-12-04 dev check.

## Technical Context

**Language/Version**: Python 3.12

**Primary Dependencies**: The existing `halo_frugal` collector, writer, checker, and Halo SFT entry point. Firecrawl and Nebius Token Factory stay the live services. Modal runs the Halo Hopper image on one H100.

**Storage**: JSONL questions and the page index under `project/artifacts/slice/`. Saved pages stay under `project/raw_crawl/`.

**Testing**: The existing `unittest` modules on the host. One test for the page cap and one for named-site generation with a fake writer. No new GPU test.

**Target Platform**: Host for collection and question writing. One H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training and scoring.

**Project Type**: CLI scripts over the current `project/` package.

**Performance Goals**: Each new site finishes collection and question writing in one sitting. Training stays the current 100-step LoRA.

**Constraints**: At most 40 pages and 20 accepted questions per new site. Do not call `generate_published`. Do not collect the selection sample again. Do not collect Adyen, Pydantic, Qdrant, PostHog, or Convex. Do not publish. The White Circle judge stays off.

**Scale/Scope**: Four training sites, one check site, and the two pilot sites already on disk.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

`.specify/memory/constitution.md` is an unfilled template. It states no ratified principle. This plan adds no gate of its own. Re-checked after the design files below: still no violation.

## Project Structure

### Documentation (this feature)

```text
specs/002-expand-train-sites/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── cli.md
└── tasks.md             # not created by this command
```

### Source Code (repository root)

```text
project/scripts/crawl_matrix.py
project/scripts/generate_dataset.py
project/scripts/prepare_sft_warmup.py
project/scripts/run_modal_train.py
project/src/halo_frugal/generate.py
project/artifacts/slice/
project/configs/sft-qwen3-4b.yaml
```

**Structure Decision**: Keep the current `project/` layout. The slice is a flag and an output directory, not a second pipeline.

## Complexity Tracking

No constitution violation, so this table is empty.
