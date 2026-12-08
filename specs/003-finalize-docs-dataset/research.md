# Dataset finalization research

**Date** December 8, 2026

## Freeze the existing inputs

**Decision.** Use the 160 existing training questions and their existing training conversations. Record separate SHA-256 digests for both. Preserve the 11 existing SGLang rows byte for byte at their source and use their original corpus. Keep the 20 TGI and Ray rows in the model-selection archive.

**Rationale.** The current files contain the expected 160, 11, and 20 records. All 191 passed the existing quotation verifier. A pairwise check using the project's normalized text and MinHash found zero overlaps among the three inputs. The pre-finalization inventory was 17 sites and 640 saved pages. During planning the manifest showed 20 site entries and 685 saved pages, including 40 for Adyen and five for Pydantic. Qdrant's cache gained pages before its aggregate count updated. Verify the per-site files before resuming. Keep already downloaded public-score pages separate until the validation workflow passes.

**Alternative considered.** The original matrix export targets at least 2,000 training rows and 400 rows per held-out split. Those limits belong to the earlier workflow. This feature needs a distinct export policy with the exact site roster and quotas in the current spec.

## Collect and write in bounded batches

**Decision.** Reuse the existing collector, saved maps, cache, writer and verifier. Within each new held-out site, select canonical documentation URLs in a stable order across useful sections, filter documented error paths and Markdown twins before scraping, and resume from persisted URL identities. Stage generation results by site and use small batches of page passages, with deliberate pairs for multi-hop. Keep verified partials and refill only the missing question types using the same fixed protocol. Apply the same protocol to every reserved site before any model scores are viewed.

**Rationale.** The collector already resumes saved URLs, but its current path rules treat a URL and its Markdown variant as distinct and allow some error paths. Earlier SGLang writing exceeded the writer's context limit before filtering. The slice writer keeps quota failure notes but discards accepted partial rows from the JSONL output. Per-site staging lets a single thin site finish with a reason while the other sites continue. Keep the 40-page cap, the original 30-useful-page floor, and the 7/6/5/2 quota. Record Firecrawl attempts and writer usage from the services.

**Alternative considered.** One request with the full site body and a full-site retry. The journal documents context-size failures and repeated shortfalls concentrated in a single question type.

## Deduplicate before any reserved score

**Decision.** Reject new candidates matching frozen training, previously seen TGI/Ray questions, or preserved SGLang questions. For remaining collisions across new validation and public-score rows, preserve the public-score row and refill the validation shortfall from its own site. Resolve this in tooling before using the new validation set for checkpoint selection. Verify all retained pairs with the existing normalized exact match and MinHash threshold. Preserve rejected-row IDs and reasons.

**Rationale.** This honors the spec's held-out priority and preserves both immutable inputs. The SGLang exception follows FR-005 and prevents previously scored questions from appearing in the public comparison. Existing LSH helpers can shortlist candidates. An exhaustive final pass over at most 391 rows is practical with precomputed signatures.

**Alternative considered.** Apply the original held-out precedence to every row. That can remove frozen training rows and can promote a near copy of an already inspected development question into the public set.

## Freeze the evaluator and the candidate

**Decision.** Use Qwen/Qwen3-4B-Instruct-2507 as the exact base. Include the existing eight-site SFT and completed 50-step GRPO checkpoints as validation candidates if their artifact and training-data provenance checks pass. Use only validation outcomes to select one candidate and freeze its revision before scoring the public set. Add the minimum fixes to the common evaluator needed for actual checkpoint loading, reachable evidence, and verifiable citations. Keep task-type scores and costs separate.

**Rationale.** The project journal records an eight-site SFT run on Modal and a 50-step GRPO run on Hugging Face Jobs. The SGLang SFT report shows fewer generated tokens and fewer malformed calls, with unchanged exact-parameter and fact scores and lower legacy citation coverage. The journal records no SGLang score for GRPO. The stock evaluation CLI still instantiates a fixture. Only 2 of 14 expected SGLang quotes appear in the current 2,000-character page view. The current scorer credits pages opened, and exact match can include chat terminators or citation text. Ready the evaluator on fixtures and validation before any reserved model run.

**Alternative considered.** Use the old reports as final, or pick a model with the best public result. Those approaches conflate different evaluator behavior with model changes or use the reserved set to make a development decision.

The eight-site SFT candidate is Modal's `/mnt/halo/halo-frugal/sft-qwen3-4b-eight-sites/checkpoint-100`. The separate fresh LoRA GRPO candidate is `grpo-qwen3-4b-3/checkpoint-50` in the private Hugging Face training bucket. Both training logs show 160 source examples before the internal split and the same base revision. Record each artifact digest and the source data and config before scoring. [Training journal](../../project/JOURNAL.md#2026-12-07-eight-site-lora)

## Package a clean rerun

**Decision.** Export verified question splits and revision-pinned, redistributable source passages that reconstruct the exact evaluation index. Include the site inventory, digests, base and adapter IDs, evaluator version, and training-data lineage. A local CPU check validates the bundle. One interpreter entry point stages public inputs into scratch and scores either frozen model in the Halo image with zero API credentials.

**Rationale.** The current exporter uploads JSONL splits and a card. The current evaluator also needs a local index built from ignored crawl files, and the adapter loader expects a staged local adapter path. Exercise anonymous download and the resulting one-command score for both checkpoints. Bound one paired timing run on the validation data before fixing the public execution profile.

**Alternative considered.** Crawl the sources again during scoring or attach the private bucket. Live text can drift and the judges cannot use a private bucket.
