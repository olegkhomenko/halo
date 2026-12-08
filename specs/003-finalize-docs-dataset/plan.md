# Implementation plan for finalizing the documentation dataset

**Branch** `work` | **Feature** `003-finalize-docs-dataset` | **Date** December 8, 2026 | **Spec** [Finalize the documentation dataset](spec.md)

## Summary

Freeze the existing 160 training questions and preserve the 11 accepted SGLang validation questions. Build the remaining held-out sets from the sites in the spec. Prepare and validate a real evaluator before scoring the reserved public set. Compare the unchanged Qwen base with one existing adapter selected on validation. The small development runs establish that the stack runs and show a citation regression on SGLang. They give a reason to check answer quality and evidence before making a submission claim.

## Technical context

| Area | Plan |
| --- | --- |
| Language and deployment | Python 3.12. Run collection, writing and deterministic verification on the host. Score checkpoints on one supported GPU inside the public Halo 1.3.0 image. |
| Dependencies | Use the current Firecrawl collector, OpenAI-compatible writer, MinHash, local search index, Hugging Face Hub libraries and Qwen/PEFT runtime. |
| Storage | Reuse the ignored crawl cache. Stage per-site rows, rejections, and final release candidates under scratch. Version the release manifest and publish data and adapter through revision-pinned Hub artifacts with participant authorization. |
| Validation | CPU fixture tests for collector, quota, leakage, exporter and evaluator behavior. Run a paired real-checkpoint validation in the Halo image. Finish with an anonymous clean-image rerun. |
| Scale | Train is exactly 160. Validation is 11 plus 20 per qualifying site, at most 131. Public score is 20 per qualifying site, at most 100. Inventory covers all 28 sites. |
| Resource controls | Reuse saved maps and pages. Each new site has a 40-page cap and a 30-useful-page floor. Track actual usage. Measure a paired validation run before fixing public execution settings. |
| Exact base | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, verified in the SFT and GRPO training logs. The existing submission manifest spells a different checkpoint and needs alignment when the actual submission is prepared. |

## Constitution check

The local Spec Kit constitution is an unratified template. The competition rules and repository instructions govern this plan. The design uses the existing Halo training outputs and project tooling. It preserves source attribution, separates development from the public score, and reports every measured result. A release candidate requires immutable inputs, verified overlap checks, and a reproducible score. Publication and `final_review` require the participant's authorization. The official cutoff is December 13 at 11:59 p.m. Pacific, December 14 at 11:59 a.m. in Tbilisi.

## Implementation sequence

1. Freeze the training JSONL, derived training conversations, original SGLang rows and corpus, and TGI/Ray model-choice rows by hash. Preserve the 17-site historical baseline and derive a current 28-site inventory from saved files. Adopt Adyen's saved pages and inspect the ongoing or partial Pydantic and Qdrant work before resuming. Coordinate a single crawl writer against that manifest. Archive exclusion reasons for the six omitted training sites.
2. Enable real base and PEFT loading in the evaluation CLI, including explicit validation mode and an external output directory. Make expected evidence accessible through bounded, deterministic passage retrieval. Score the final answer's citations from observed passages, normalize exact-value answers independently of citations, and save per-task outputs and failure reasons. Exercise the harness on SGLang plus one new validation site before proceeding.
3. Finish the six allowed validation sites and stage the five reserved public sites separately. Reuse cached pages, generate in bounded batches, and keep per-type shortfalls. Resolve overlaps before any expanded validation score is used for selection. Recheck each included site's full quota after filtering. Freeze the rows, eligible-site lists, corpus, inventory, and evaluator revision.
4. Validate current artifacts and compare the base, eight-site Modal SFT adapter, and existing Hugging Face GRPO adapter under one evaluation protocol. Apply the validation selection rule in the command contract and freeze the selected artifact digest. Compare it against the same base on the frozen public rows over three paired seeds with the same hardware, decoding, and evidence budget. Report each seed, the per-type scores with denominators, and all regressions. For greedy decoding, treat the seeds as repeatability runs. The spec calls for comparing existing checkpoints, so training stays outside this feature.
5. Assemble the validated release bundle, including the exact training inputs used for the selected recipe, the question splits, redistributable passages, and version and license metadata. Run the same one-command scorer for base and adapter in a clean image with anonymous staged inputs. If a required score, corpus right, or artifact is missing, record the incomplete deliverable. Use the measured results to prepare the manifest and writeup.

## Project structure

```text
specs/003-finalize-docs-dataset/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/finalization.md

project/
├── scripts/
│   ├── crawl_matrix.py
│   ├── generate_dataset.py
│   ├── finalize_dataset.py      # assemble and validate the release candidate
│   ├── build_index.py
│   ├── export_dataset.py
│   └── eval_model.py
├── src/halo_frugal/
│   ├── clean.py, collect.py, generate.py, verify.py
│   ├── index_store.py, eval_agent.py, checkpoint_completer.py, eval_score.py
│   └── export_hub.py
└── tests/
```

Extend the existing collector, writer, and evaluator. Add one assembly entry point for the new site policy, inventory, and bundle validation. Retain the earlier full-matrix export profile for existing callers.

## Post-design check

[Research](research.md), the [data model](data-model.md), the [command contracts](contracts/finalization.md), and the [validation guide](quickstart.md) agree on the training freeze, the distinct development and public sets, and the gate for a clean rerun. The plan introduces no additional service. The test corpus stays sealed from scoring until the candidate and evaluator are frozen.
