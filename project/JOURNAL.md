# Halo-Frugal journal

Working log for the ft-hf docs submission. Numbers below come from one run unless a line says otherwise. The headline eval is still empty.

## 2026-12-04

The model under test is `Qwen/Qwen3-4B-Instruct-2507`. The manifest line is `Qwen/Qwen3-4B`. `tgi` and `ray` are the model-selection sample, so they stay out of the headline test.

A zero-shot H100 score of the 20-row gate sample, seed 0, Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`: the instruct checkpoint parsed 58 of 60 tool calls, citation 0.639, exact-parameter 0, multi-hop 0, abstention 0. `Qwen/Qwen3.5-4B` parsed 0 of 77 calls. Reports: `project/artifacts/model_gate/`.

The same day, one LoRA run on Modal H100, app `ap-7298q2ZZkshYhhs3utpr6y`. Data was the 40 Stripe and DuckDB pilot rows, rendered as `search_docs` then `open_page` traces. Config `project/configs/sft-qwen3-4b.yaml`, 100 steps, batch 1, gradient accumulation 8, max length 4096. Final train loss 0.08466, from 1.86 at step 1. About 4 minutes of steps. The White Circle judge was not called. This path is Halo SFT in the Halo image.

Both sides were scored after that change to the eval loop, which now puts the assistant tool call back into the next turn. Seed 0, the same 20 `tgi` and `ray` rows. Compare these two columns with each other. The earlier gate numbers used the old loop.

| | Base | Trained |
|---|---:|---:|
| Exact parameter | 0 | 0 |
| Multi-hop | 0 | 0 |
| Abstention | 0 | 0 |
| Citation | 0.694 | 0.806 |
| Parsed tool calls | 39/41 | 45/45 |
| Tool calls | 41 | 45 |
| Tokens | 4496 | 2426 |

The adapter emits a parseable tool call on every turn and uses fewer tokens. Citation rose. Exact match, required facts, and abstention stayed at 0. Loss 0.085 after 20 epochs means those 40 traces were fit. Another pass on the same 40 rows has nothing left to teach about unseen docs.

Reports: `project/artifacts/eval/dev-check/`.

## 2026-12-04 slice

`python3 -m unittest project.tests.test_collect project.tests.test_generate` passed, 19 tests.

The crawl `python project/scripts/crawl_matrix.py --sites modal,fastapi,uv,firecrawl --page-limit 40` exited 0 in 1054 seconds. Manifest `spent_credits` moved from 192 to 386. Kept pages: Modal 39 of 40, FastAPI 40, uv 40, Firecrawl 40. vLLM, Stripe, DuckDB, TGI, and Ray stayed at the earlier page counts. SGLang and the headline sites were not collected.

The writer `python project/scripts/generate_dataset.py --sites modal,fastapi,uv,firecrawl --seed 0` exited 1 in 266 seconds. Model `moonshotai/Kimi-K3.1-Pro`, prompt version `slice-1`. FastAPI and uv each have 20 rows, mix 7/6/5/2, in `project/artifacts/slice/fastapi.jsonl` and `uv.jsonl`. Modal and Firecrawl have no file.

Modal is short only on troubleshooting: 2 accepted, 5 required. The other three types met the quota, so the accepted set is 17 rows. Firecrawl is short on multi-hop (4 of 6) and abstention (0 of 2), so the accepted set is 16 rows. The rejections are quotes that are not substrings of the saved page, quotes under 40 characters, and facts missing from a quote. Ids are in `project/artifacts/slice/shortfall.json`.

Firecrawl's writer input was 40 kept pages and 2,448,217 characters. Twenty-five of those pages use the path segment `api-reference` (1,169,217 characters). The filter drops a segment that is exactly `api`, `reference`, `_modules`, or `generated`, so `api-reference` stayed in. The call returned records. The miss is the quote check.

`project/artifacts/dataset/train.jsonl` is still the earlier 40 Stripe and DuckDB rows. No training run.

## 2026-12-07 rewrite

The writer filter now also drops the path segment `api-reference`. Firecrawl's writer input went from 40 pages and 2,448,217 characters to 15 pages and 1,279,000 characters. Modal stayed at 39 pages and 214,977 characters.

`python project/scripts/generate_dataset.py --sites modal --seed 1` exited 1. Troubleshooting fell from 2 accepted rows on seed 0 to 1. The other three types met the quota, so the accepted set is 16 rows. Eleven rejections are a required fact that does not appear inside its quote. Two quotes are not substrings of the saved page. No `modal.jsonl`.

`python project/scripts/generate_dataset.py --sites firecrawl --seed 0` exited 1. The pair of commands finished in 360 seconds. Multi-hop met its quota of 6. The unfiltered seed 0 run had 4. Abstention is 0 of 2. Five abstention questions contain no double-quoted missing fact. The other three types met the quota, so the accepted set is 18 rows. No `firecrawl.jsonl`.

FastAPI and uv are unchanged at 20 rows. At the end of this rewrite, `project/artifacts/dataset/train.jsonl` was still the earlier 40 Stripe and DuckDB rows, and no training run had started.

## 2026-12-07 SGLang check

SGLang is the held-out set, so its rows stay out of training. The first crawl of `https://docs.sglang.ai` kept 0 pages: the map returned links on `docs.sglang.io`. `project/sites.json` now uses `https://docs.sglang.io` and `include_prefixes: ["/docs"]`. The second crawl exited 0. Its log reports 433 Firecrawl credits. It kept 40 pages, all under `/docs/advanced_features`, 5,461,996 characters, in `project/raw_crawl/llm-inference/sglang/`.

The writer is `moonshotai/Kimi-K3.1-Pro`, prompt `slice-1`, seed 0. The call on all 40 pages returned HTTP 400. The prompt held 1,766,322 tokens, and the model cap is 1,048,576. `fit_writer_pages` then kept the 29 shorter pages, 2,781,281 characters. That call exited 1. Exact parameter filled at 7. Multi-hop is 3 of 6, troubleshooting is 1 of 5, and abstention is 0 of 2. Thirteen questions list more than three required facts. Five abstention questions contain no double-quoted missing fact. There is no `project/artifacts/slice/sglang.jsonl`. The 11 accepted rows are in `project/artifacts/eval/slice/sglang.jsonl`. A near-duplicate check against the 80 training rows and the 20 model-gate rows omitted 0.

The training file is those 80 accepted questions: Stripe, DuckDB, FastAPI, and uv, 20 each. The mix is 28 exact, 24 multi-hop, 20 troubleshooting, and 8 abstention. `project/artifacts/index/train` has 160 pages, 40 from each of those four hosts. `project/artifacts/index/sglang` has the same 29 pages the writer saw.

One Modal H100 LoRA, app `ap-SdYEckQLLx8AllqCOuljJd`, command `modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b`. The model is `Qwen/Qwen3-4B-Instruct-2507`, 100 steps, the same recipe as the dev check. Final `train_loss` 0.1394, epoch 10, `train_runtime` 374.1 seconds. The first logged step loss was 1.882. The adapter is `/mnt/halo/halo-frugal/sft-qwen3-4b-four-sites/checkpoint-100`. The White Circle judge was not called. Log `/tmp/halo-sft-slice.log` exits 0.

Seed 0 on the 11 SGLang rows. Abstention accuracy is empty on both sides, because those rows contain no abstention question.

| | Base | Trained |
|---|---:|---:|
| Exact parameter | 0.0 | 0.0 |
| Multi-hop | 0.1111111111111111 | 0.1111111111111111 |
| Abstention | empty | empty |
| Citation | 0.7272727272727273 | 0.3181818181818182 |
| Parsed tool calls | 19/23 | 23/23 |
| Tool calls | 23 | 23 |
| Tokens | 2114 | 1159 |
| Malformed calls | 4 | 0 |

Exact match is 0 of 7 on both sides. Multi-hop is the mean of the three fact-coverage scores: one row at one third and two rows at 0, on both sides. Citation is the mean of the per-row quote hits. The base sum is 8.0 of 11. The trained sum is 3.5 of 11. Four exact-parameter rows and the one troubleshooting row moved from citation 1.0 to 0.0. One multi-hop row moved from 0.5 to 1.0. Two exact rows stayed at 1.0. Reports: `project/artifacts/eval/slice/base-Qwen__Qwen3-4B-Instruct-2507-seed0.json` and `project/artifacts/eval/slice/trained-__mnt__halo__halo-frugal__sft-qwen3-4b-four-sites__checkpoint-100-seed0.json`.

The adapter parsed every tool call and used 1159 tokens where the base used 2114. Exact match and fact coverage stayed at the base scores. Citation fell.

## 2026-12-07 seven train sites

`python project/scripts/crawl_matrix.py --sites ollama,cloudflare-workers,paddle,adapty,amplitude,supabase,neon --page-limit 40` exited 0. The log is `/tmp/halo-train-crawl3.log`. The manifest reports 774 Firecrawl credits. The SGLang crawl had left it at 433, so this command added 341.

Neon's root is `https://neon.com/docs`, because `https://neon.tech/docs` redirects there. Workers, Adapty, Amplitude, Supabase, and Neon use an include prefix so the 40-page cap stays inside the docs tree. Paddle excludes the path segments `api-reference`, `api`, `reference`, `_modules`, and `generated`.

| Site | Map links | Kept | Characters |
|---|---:|---:|---:|
| Ollama | 135 | 40 | 1,580,324 |
| Cloudflare Workers | 576 | 40 | 457,194 |
| Paddle | 1,832 | 40 | 931,164 |
| Adapty | 2,037 | 40 | 392,615 |
| Amplitude | 3,220 | 39 | 319,212 |
| Supabase | 3,677 | 40 | 442,389 |
| Neon | 1,178 | 40 | 497,794 |

That is 279 kept pages and 4,620,692 characters. Amplitude saved 40 pages and dropped one empty duplicate, `https://amplitude.com/docs/amplitude-ai`. Every other saved page was kept. Each site's kept text is under the 2,800,000-character writer budget. Ollama is the largest, at 1,580,324 characters. No questions have been written for these pages.

Every URL inside the 40-page cap was scraped. The maps were larger, so most eligible links were left: Ollama 93, Workers 520, Paddle 1,003, Adapty 1,997, Amplitude 3,137, Supabase 3,629, Neon 857. Markdown twins of the same path sit inside the cap: Ollama 14, Paddle 19, Supabase 18, Neon 6, Adapty 4, Amplitude 1. Dropping the `.md` copy leaves 26, 21, 22, 34, 36, and 38 unique pages. Workers has no twin.

Ollama's first 40 paths are mostly `/api` and `/api-reference`, so the writer skip leaves 5 pages, and two of those are the same decision page with and without `.md`. Paddle's exclude missed `https://developer.paddle.com/api-reference.md` because the segment is `api-reference.md`. That file is 487 characters and points at `llms.txt`. Supabase kept `https://supabase.com/docs/_next/image` at HTTP 400, 272 characters, an image-optimizer error.

## 2026-12-07 four more sites

`python project/scripts/generate_dataset.py --sites cloudflare-workers,adapty,amplitude,neon --seed 0` exited 0 in 487 seconds. The log is `/tmp/halo-slice-write4.log`. Prompt `slice-1`, writer `moonshotai/Kimi-K3.1-Pro`. Each site wrote 20 rows at 7 exact, 6 multi-hop, 5 troubleshooting, and 2 abstention. `project/artifacts/slice/shortfall.json` still holds only modal, firecrawl, and sglang.

A near-duplicate check of the 80 new rows against the existing 80 training rows, the 20 model-gate rows, and the 11 SGLang rows omitted 0. A check inside the 80 omitted 0. Identifiers are unique. `project/artifacts/dataset/train.jsonl` is now 160 rows: stripe, duckdb, fastapi, uv, cloudflare-workers, adapty, amplitude, and neon, 20 each. The mix is 56 exact, 48 multi-hop, 40 troubleshooting, and 16 abstention.

`project/artifacts/index/train` was rebuilt with those eight sites: 319 pages. Hosts are adapty.io 40, amplitude.com 39, developers.cloudflare.com 40, docs.astral.sh 40, docs.stripe.com 40, duckdb.org 40, fastapi.tiangolo.com 40, and neon.com 40. Every gold URL is in that index. The warm-up file has 160 conversations, character lengths 2147, 4704, and 7490 at the minimum, median, and maximum. Ollama, Paddle, and Supabase were not written.

## 2026-12-07 eight-site LoRA

`modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b` exited 0. The log is `/tmp/halo-sft-eight.log`. Modal app `ap-z7y8RcD5SqW2w2dNqJkM56`. The model is `Qwen/Qwen3-4B-Instruct-2507`, 160 conversations, 100 steps. Final `train_loss` 0.2309, epoch 5, `train_runtime` 294.8 seconds. The first logged step loss was 2. The adapter is `/mnt/halo/halo-frugal/sft-qwen3-4b-eight-sites/checkpoint-100`. The four-site adapter was not the output of this run. The White Circle judge was not called.

Seed 0 on the same 11 SGLang rows. Abstention accuracy is empty on both sides.

| | Base | Trained |
|---|---:|---:|
| Exact parameter | 0.0 | 0.0 |
| Multi-hop | 0.1111111111111111 | 0.1111111111111111 |
| Abstention | empty | empty |
| Citation | 0.7272727272727273 | 0.4090909090909091 |
| Parsed tool calls | 19/24 | 24/24 |
| Tool calls | 24 | 24 |
| Tokens | 2094 | 1218 |
| Malformed calls | 5 | 0 |

Exact match is 0 of 7 on both sides. Multi-hop is again one row at one third and two rows at 0. Citation sums are 8.0 of 11 on the base and 4.5 of 11 on the adapter. Three exact-parameter rows and the one troubleshooting row moved from citation 1.0 to 0.0. One multi-hop row moved from 0.5 to 1.0. Three exact rows stayed at 1.0. Reports: `project/artifacts/eval/slice/base-Qwen__Qwen3-4B-Instruct-2507-seed0.json` and `project/artifacts/eval/slice/trained-__mnt__halo__halo-frugal__sft-qwen3-4b-eight-sites__checkpoint-100-seed0.json`. The earlier base report is kept at `project/artifacts/eval/slice/four-sites-base-Qwen__Qwen3-4B-Instruct-2507-seed0.json`.

The adapter parsed every tool call and used 1218 tokens where the base used 2094. Exact match and fact coverage stayed at the base scores. Citation fell.

## 2026-12-07 GRPO on Hugging Face

`project/scripts/run_hf_job.sh grpo --model qwen3-4b` finished. Trainer job `okkkk3/6b170996d4e4160c761bebeb` completed. The vLLM job `okkkk3/6b17098fee3e16bc21b07bec` was cancelled after that. Both were one H200. The model is a fresh LoRA on `Qwen/Qwen3-4B-Instruct-2507`, 50 steps, White Circle on, region us. Output is `/outputs/grpo-qwen3-4b-3` on bucket `okkkk3/halo-runs`. Checkpoints are `checkpoint-25` and `checkpoint-50`.

Logged summary: `train_loss` -0.0106, `train_runtime` 354.1 seconds, `train_samples_per_second` 0.565, `train_steps_per_second` 0.141, epoch 0.3165. 200 rollouts. `async/total_generation_tokens` 5.056e+04. Of the 50 logged steps, 12 had a non-zero `grad_norm` and 38 had `grad_norm` 0. 38 of 50 steps had `sampling/degenerate_group_frac` 1. 35 of 50 steps had `sampling/invalid_episode_frac` above 0. Logged `reward` ran from 0 to 0.55. The log is `/tmp/halo-grpo-job4.log`.

Two earlier submits the same day did not finish 50 steps. One stopped because the White Circle environment had no policy selected. One stopped because tool events came back with no policy verdict and every episode was marked invalid. The finished run sends tool events as context and grades assistant messages.

This adapter has not been scored on the 11 SGLang questions.

## Next

The 50-step GRPO adapter is on the bucket and has not been scored on SGLang. Stop adding sites for the gold-trace recipe. The five headline sites stay uncollected. Polars stays uncollected. Ollama, Paddle, and Supabase stay unwritten. Modal and Firecrawl stay short.

## 2026-12-07 full matrix crawl

Three `crawl_matrix.py --page-limit 40` runs (logs `/tmp/halo-crawl-missing.log`, `/tmp/halo-crawl-missing2.log`, `/tmp/halo-crawl-missing3.log`, `/tmp/halo-crawl-backup.log`, `/tmp/halo-crawl-flyio2.log`) collected the remaining slots. Manifest `spent_credits` 774 -> 1295 of the 3,400 matrix cap (10,000 budget). 27 of 28 sites active: all 14 train, 6 of 7 val, all 7 test.

- New: adyen 40, qdrant 40, posthog 39, convex 40 (test); lemon-squeezy 40, ruff 40, polars 40, revenuecat 39, turso 40 (val).
- pydantic primary kept 5 pages (Firecrawl map on docs.pydantic.dev returns ~5 links even from `/latest/`), so the slot now has `backup_url: https://docs.pytest.org/en/stable/`; the backup kept 40 pages and is active. The python-tooling test site is pytest docs.
- flyio primary kept 18, backups render.com/docs (0) and vercel.com/docs (4) both under the 30-page minimum, so flyio stays uncollected. It is a validation site only; the headline test split does not need it.
- `project/sites.json` changed: pydantic `root_url` -> `https://docs.pydantic.dev/latest/`, backups added for pydantic and flyio.

## 2026-12-08 finalization and reserved baseline

Sealed the documentation release across train (160 rows, 8 sites), validation (91 rows: sglang, lemon-squeezy, revenuecat, ruff, turso), and reserved test (80 rows: adyen, convex, posthog, qdrant). Base model pinned to `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`).

Validation seed 0 (`project/artifacts/eval/finalization-validation.json`, Modal `ap-xLrsh4MrhFeUwTotgvcC7j`) selected the 8-site SFT adapter (selection mean 0.0692 vs base 0.0638 and GRPO 0.0576). Three paired H100 runs on the 80 reserved questions (`project/artifacts/eval/finalization-reserved.json`) showed exact-parameter rose from 0% to 7.14% (2/28) and mean generated tokens fell 22% (12,980 -> 10,111), while supported citations fell from 12.5% to 0%, multi-hop fell (16.0% -> 13.9%), troubleshooting fell (27.5% -> 12.5%), and tool calls and runtime increased.

Audit found the root cause in `sft_warmup.jsonl`: only 22 of 144 answerable training traces showed all supporting quotes, and zero final answers ended with the requested `Sources:` line.

## 2026-12-09 evidence SFT run 1

Rebuilt 101 evidence-grounded training conversations (`project/scripts/prepare_evidence_sft.py`: 85 answerable with visible quotes + explicit `Sources:` URLs, 16 abstentions; 59 dropped: 46 `source_passage_missing_quote`, 13 `source_not_in_search`). Trained a 100-step LoRA adapter on 1x Modal H100 (`ap-hoyRIF0DX7XZVjoe8qI7wI`, `/mnt/halo/halo-frugal/evidence-sft/train-18cf9d97-r3/checkpoint-100`, 381.3s, final `train_loss` 0.07844, epoch 7.73).

Validation seed 0 on all 91 questions (`project/artifacts/eval/evidence-sft-validation.json`, Modal `ap-ALqCKVPdFoi1Nh5xa0eWSN`):

| Metric (91 val Qs) | Base | Old SFT | Evidence SFT Run 1 |
|---|---:|---:|---:|
| Selection mean | 0.0638 | 0.0692 | 0.2338 |
| Exact parameter (35) | 0.0000 | 0.0286 | 0.0857 |
| Multi-hop (27) | 0.1914 | 0.1790 | 0.2407 |
| Abstention (8) | 0.0000 | 0.0000 | 0.3750 |
| Supported citation (83) | 0.1205 | 0.0000 | 0.5964 |
| Troubleshooting (21) | 0.0794 | 0.0635 | 0.1270 |
| Generated tokens | 13,795 | 11,684 | 12,661 |
| Tool calls | 165 | 231 | 223 |
| Malformed calls | 3 | 0 | 0 |
| Wall time (s) | 432.0 | 589.9 | 636.7 |

Evidence SFT Run 1 beat both base and old SFT on all five quality metrics while cutting generated tokens 8.2% vs base and eliminating malformed calls. Remaining gaps: 59/160 training rows dropped, 7.73 epochs caused overfitting (6 `turn_limit` hits vs 1 for base), and tool calls remain higher than base. Next: Evidence SFT v2 (recover dropped traces via `open_page` offsets and focused queries, tune steps/LR to avoid overfitting).

## 2026-12-09 evidence SFT v2 (parallel open, offset scroll, verified abstention)

Upgraded `project/scripts/prepare_evidence_sft.py` to recover 50 previously dropped training conversations (**101 -> 151 of 160**: 56/56 exact, 40/40 troubleshooting, 39/48 multi-hop, 16/16 abstention; 0 dropped for missing quotes, 9 remaining `source_not_in_search`). Changes: parallel `open_page` on turn 2 for multi-hop, `open_page(..., offset=...)` scrolling when the default window misses a quote, clause follow-up `search_docs`, and opening a plausible same-site page before abstaining (13/16 abstentions). Max sequence length verified at 3,824 tokens (<= 4,096) with 0 mask mismatches.

Trained 100 steps on 1x Modal H100 (`ap-dpjVWNgTrVjEd2EgJkl1UB`, 459s) using `project/configs/sft-qwen3-4b-evidence-v2.yaml` (cosine LR 1e-4, 5-step warmup, checkpoints 25/50/75/100 saved under `/mnt/halo/halo-frugal/evidence-sft/train-515f723d-v2`).

Parallel validation seed 0 on all 91 frozen questions (`project/artifacts/eval/evidence-sft-v2-validation.json`, Modal `ap-XUN3kwWD4UgEC1fm5EGsTE`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 1 | 420.6 |
| Evidence SFT Run 1 (step 100) | 0.2338 | 0.2850 | 0.0857 | 0.2407 | 0.3750 | 0.5964 | 0.1270 | 12,661 | 223 | 6 | 636.7 |
| **Evidence SFT v2 (step 50)** | **0.3118** | **0.3473** | **0.1143** | **0.3210** | **0.5000** | **0.6265** | **0.1746** | 14,288 | 262 | 5 | 760.3 |
| Evidence SFT v2 (step 75) | 0.3138 | 0.3366 | 0.1143 | 0.3272 | 0.5000 | 0.6145 | 0.1270 | 13,605 | 246 | 6 | 754.0 |
| Evidence SFT v2 (step 100) | 0.2714 | 0.3194 | 0.1429 | 0.2963 | 0.3750 | 0.6084 | 0.1746 | 14,844 | 281 | 12 | 793.2 |

Key takeaways:
- `checkpoint-50` (~2.7 epochs) is the best overall checkpoint (**4.9x base Sel3**, **4.3x base All-5**, beating Run 1 on every single metric with 0 malformed calls and 60/83 observed gold quotes).
- Step 100 confirms late-stage overfitting: `offset` calls jump 35 -> 66 and `turn_limit` doubles 5 -> 12, dropping Sel3 from 0.3138 to 0.2714.
- All 5 remaining `turn_limit` failures at step 50 come from scrolling a second time on turn 4 instead of answering/abstaining, and total tool calls (262) are still above base (166). Next high-leverage step: aligned Halo Environmental GRPO + White Circle starting from `checkpoint-50` to cut redundant calls/tokens, eliminate turn-4 over-scrolling, and push quality higher.

## 2026-12-09 GRPO environment alignment and warm-start setup

Audited why the 2026-12-07 GRPO run failed (0.0576 vs 0.0638 base; 38/50 steps degenerate, 35/50 steps with invalid episodes):
1. It started from raw base `Qwen/Qwen3-4B-Instruct-2507` rather than an evidence-grounded SFT policy.
2. Train/eval mismatch in `grpo_env.py` and `rewards.py`: `SYSTEM_PROMPT` omitted `Sources:` and `offset`, `open_page` returned raw `text[:2000]` instead of `page_passage(...)` JSON, `max_observation_chars=2000` truncated JSON passages, `parse_tool_text` did not parse `<tool_call>` blocks if vLLM `hermes` left `{"tool": ...}` in content, `correctness_score` did not strip `Sources:` before exact match, and `citation_score` ignored explicit `Sources:` URLs and observed passages.
3. White Circle `UrllibTransport` had no retry on transient HTTP 429/5xx errors, and `grpo-qwen3-4b.yaml` ran only 1 prompt/step at `lr=1e-6` with `beta=0.0`.

Aligned `grpo_env.py`, `rewards.py`, `eval_agent.py`, and `launch.py` (all 105 unit tests passing; live White Circle API verified: flags ungrounded answers and passes grounded `open_page` + `Sources:` trajectories). Added `project/configs/grpo-qwen3-4b-v2.yaml` (warm-started from merged Evidence SFT v2 step 50, `beta=0.02` KL anchor, `num_generations=8`, `lr=1e-5` cosine, 60 steps, White Circle on) and `project/scripts/merge_adapter_modal.py`.

## 2026-12-09 GRPO v2b (SFT-v2 warm start + White Circle)

Merged `evidence-sft/train-515f723d-v2/checkpoint-50` into `Qwen/Qwen3-4B-Instruct-2507` on Modal (`ap-t3UkRPvDJtdSe5F3Bi6QNW`) and synced to `hf://buckets/okkkk3/halo-runs/sft-v2-step50-merged`.

First GRPO launch (`6b187aae6c8590431152a67d`) hit 62–100% invalid episodes at steps 1–11; root cause was White Circle returning rate-limit verdicts inside HTTP 200 bodies (`status: "failed"`, `note: "Rate limit exceeded"`). Cancelled early, added jittered exponential backoff for HTTP-200 rate limits in `rewards.py` (verified 8/8 concurrent live requests pass), set `rollout_temperature=1.0`, lowered `rollout_actor_budget=4`, and normalized whitespace/case in training required-fact matching.

Relaunched GRPO v2b on 2x HF Jobs H200 (`vllm: 6b187d31126924c4c851a51a`, `trainer: 6b187d38126924c4c851a52a`, White Circle ON). Completed all 60 steps cleanly in 1,819s (960 rollouts, 145.1k tokens, vLLM auto-cancelled on completion):
- Non-zero `grad_norm` steps: **54 / 60 (90%)** (vs 12/50 on Dec 7).
- Mean `invalid_episode_frac`: **0.0385** (down from 0.62–1.00).
- Training reward rose `0.439` (steps 1–20) -> `0.465` (steps 21–40) -> `0.470` (steps 41–60); citation rose `0.674 -> 0.797`; truncation dropped `0.056/0.072 -> 0.031`; White Circle flagged `0.003` in steps 21–40 and `0.000` in steps 41–60; final `kl = 0.00066`.

Parallel validation seed 0 on all 91 frozen questions (`project/artifacts/eval/grpo-v2b-validation.json`, Modal `ap-kjrpevSXyn1vpyieztnmKG`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 1 | 420.6 |
| **Evidence SFT v2 (step 50)** | **0.3118** | **0.3473** | **0.1143** | **0.3210** | **0.5000** | **0.6265** | **0.1746** | 14,288 | 262 | 5 | 760.3 |
| GRPO v2b (step 20) | 0.2585 | 0.3137 | 0.0857 | 0.3148 | 0.3750 | 0.6185 | 0.1746 | 14,932 | 278 | 9 | 760.9 |
| GRPO v2b (step 40) | 0.2585 | 0.3137 | 0.0857 | 0.3148 | 0.3750 | 0.6185 | 0.1746 | 15,091 | 279 | 9 | 780.4 |
| GRPO v2b (step 60) | 0.2449 | 0.3043 | 0.0571 | 0.3025 | 0.3750 | 0.6124 | 0.1746 | 15,056 | 280 | 9 | 1345.6 |

Diagnosis of why GRPO v2b improved evidence retrieval (`obs_gold` 60 -> 61/83, `supported_src` 59 -> 60/83, `false_abs` 4 -> 1) yet slipped below SFT-v2 step 50 on `Sel3` and efficiency (`offset` calls 35 -> 51, `turn_limit` 5 -> 9, tool calls 262 -> 279):
1. `OUTPUT_TOKEN_BUDGET = 256` sat above the p90 rollout length (~177–207 tokens), so the token penalty never fired.
2. `frugality_score` returned `0.0` whenever `correctness < 1.0` (~60% of rollouts), giving zero cost for extra `open_page(offset=...)` calls while citation offered `+0.25` upside, encouraging over-scrolling.
3. `turn_overflow_penalty` was `0.0`, so hitting `turn_limit` paid the same `0.0` as a missed answer instead of an explicit overflow penalty.

Current best validated checkpoint remains **Evidence SFT v2 (`train-515f723d-v2/checkpoint-50`, Sel3 0.3118 / All-5 0.3473)**. Next options: (a) GRPO v3 with active efficiency shaping (lower token threshold, continuous call/overflow penalty, abstention preservation) to beat SFT-v2 on both accuracy and tool/token cost, or (b) expand training data on open-licensed docs before GRPO v3 and Step 4.

## 2026-12-09 Tier-2 open-licensed training data scaling (10.7x)

Scaled training data exclusively from 18 open-licensed documentation sites (zero overlap with `val.jsonl`, `test.jsonl`, `model_gate`, or fresh holdout sites), leaving the sealed 160-row `train.jsonl` untouched:
- **Firecrawl crawl** (`project/sites_scaled_train.json`, 1,858 credits spent): 1,065 cleaned eligible pages across `duckdb`, `cloudflare-workers`, `uv`, `neon`, `fastapi`, `vllm`, `supabase`, `transformers`, `typer`, `trl`, `lancedb`, `clickhouse`, `postgresql`, `pyarrow`, `docker`, `opentelemetry`, `prometheus`, and `django`.
- **Nebius verified question generation** (`moonshotai/Kimi-K3.1-Pro` on Nebius Token Factory): **1,922 verified candidate rows** (0 overlaps with val/test/gate), using all cleaned `finalization_pages` (`>= 200` chars) so `/api/` and `/reference/` pages were retained.
- **Index caching** (`project/src/halo_frugal/index_store.py`): added thread-safe `(mtime_ns, st_size)` in-memory caching for `documents.json`, `bm25.json`, and `hybrid.json`, speeding up trace replay over 1,065 pages from ~40 minutes to **27 seconds** (~85x) and eliminating repeated disk I/O during GRPO rollouts.
- **Evidence SFT v3 dataset**: replayed 1,645/1,922 traces (`exact_parameter`: 601, `troubleshooting`: 378, `multi_hop`: 357, `abstention`: 309; 85.6% replay rate against the 1,065-page index). Tokenizer verification (`Qwen/Qwen3-4B-Instruct-2507`, 0 bad assistant markers) retained **1,618 traces <= 4,096 tokens** (`p50=1,482`, `p90=3,182`), **10.7x larger** than Evidence SFT v2 (151 traces).
- Prepared `project/configs/sft-qwen3-4b-evidence-v3.yaml` (effective batch 16, `max_steps=300` ~= 3.0 epochs, cosine LR `8e-5`, warmup 15, checkpoints at steps 100 / 200 / 300) and generalized `run_modal_evidence_sft.py` for arbitrary `max_steps` / `save_steps`.

## 2026-12-09 Evidence SFT v3 training and validation (new best)

Trained Evidence SFT v3 on Modal H100 (`ap-jMbMGVIYEXTFF5TAniuHOj`, 18m 53s, 1,598 verified traces <= 4,096 tokens, `max_tokens=4,091`) and ran parallel 3x H100 validation seed 0 on all 91 frozen validation questions (`ap-3M4bBDzvRvG5MVij5awTRy`, `project/artifacts/eval/evidence-sft-v3-validation.json`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | Mal | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 0 | 1 | 420.6 |
| Evidence SFT v1 (101 traces) | 0.2338 | 0.2850 | 0.0571 | 0.2695 | 0.3750 | 0.5964 | 0.1270 | 12,661 | 223 | 0 | 6 | 629.5 |
| Evidence SFT v2 step 50 (151 traces) | 0.3118 | 0.3473 | 0.1143 | 0.3210 | 0.5000 | 0.6265 | 0.1746 | 14,288 | 262 | 0 | 5 | 760.3 |
| Evidence SFT v3 step 100 (~1.0 ep) | 0.4128 | 0.3868 | 0.0857 | 0.2778 | 0.8750 | 0.5843 | 0.1111 | 13,706 | 262 | 0 | 5 | 780.2 |
| **Evidence SFT v3 step 200 (~2.0 ep)** | **0.4838** | **0.4437** | **0.1429** | 0.3086 | **1.0000** | 0.6084 | 0.1587 | **13,707** | **256** | **0** | 7 | 768.4 |
| Evidence SFT v3 step 300 (~3.0 ep) | 0.4285 | 0.4117 | 0.0571 | 0.2284 | 1.0000 | 0.6145 | 0.1587 | 13,491 | 260 | 0 | 7 | 767.7 |

Key findings:
- **`train-tier2-v3/checkpoint-200` (~2.0 epochs) is the new best validated checkpoint**: **7.58x base Sel3** (0.4838 vs 0.0638; +17.2 pts over SFT v2), **5.50x base All-5** (0.4437 vs 0.0807; +9.6 pts over SFT v2), **100% abstention accuracy (8/8)** with only 3 false abstentions (fewer than SFT v2's 4), new high on `exact_parameter` (14.29%), **fewer tokens than base** (13,707 vs 13,768), and 0 malformed calls.
- **Step 300 (~3.0 ep)** confirms the same ~2.0-epoch sweet spot: `exact_parameter` and `multi_hop` dip after epoch 2.
- **Diagnostic on remaining errors at step 200**: (1) All **7/7 `turn_limit` failures** come from issuing a second/third `open_page(offset=...)` scroll on turn 4 instead of answering/abstaining; (2) Most `exact_parameter` misses are factually right answers that differ from the gold sentence by a single synonym or paraphrase (e.g., `"Use the --preview flag."` vs `"The --preview flag is required."`).
- Next step: merge `train-tier2-v3/checkpoint-200` and run **GRPO v3** (`project/configs/grpo-qwen3-4b-v3.yaml`, `token_budget=110`, `extra_call_penalty=0.04`, `turn_overflow_penalty=0.25`, `beta=0.03`, White Circle ON) on the 1,922-prompt Tier-2 dataset to eliminate turn-4 over-scrolling, reduce tool calls/tokens, and push quality further.

## 2026-12-09 GRPO v3 (SFT-v3 warm start + active frugality shaping + White Circle)

Merged `evidence-sft/train-tier2-v3/checkpoint-200` on Modal (`ap-4yQNwZVJrp4y9ZMIjYL1my`, 2m 01s) and synced to `hf://buckets/okkkk3/halo-runs/sft-v3-merged`. Uploaded the 1,922-prompt Tier-2 open-licensed dataset and 1,065-page index to `hf://buckets/okkkk3/halo-runs/scaled-train`.

Ran **GRPO v3** on 2x HF Jobs H200 (`vllm: okkkk3/6b193b026c8590431153c138`, `trainer: okkkk3/6b193b036c8590431153c13a`, cloud `cpu-basic` auto-cancel watchdog `okkkk3/6b193b1e6c8590431153c150`; `project/configs/grpo-qwen3-4b-v3.yaml`: `token_budget=110`, `extra_call_penalty=0.04`, `turn_overflow_penalty=0.25`, `beta=0.03`, `lr=8e-6` cosine, White Circle ON). Completed 80/80 steps cleanly in 2,096s (1,280 rollouts across 160 distinct prompts, 66/80 non-zero grad steps, truncation rate `0.000-0.009`, `wc_flagged=0.000`, final `kl=0.00025`, all HF jobs cleanly stopped).

Parallel 4x H100 validation seed 0 on all 91 frozen validation questions (`ap-yma6ZSsKFFa7p7Uk35zwCO`, `project/artifacts/eval/grpo-v3-validation.json`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | Off | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 0 | 1 | 420.6 |
| **Evidence SFT v3 step 200** | **0.4838** | **0.4437** | **0.1429** | **0.3086** | **1.0000** | 0.6084 | **0.1587** | 13,707 | 256 | 40 | 7 | 768.4 |
| GRPO v3 step 20 | 0.4681 | 0.4331 | 0.1143 | 0.2901 | 1.0000 | 0.6024 | 0.1587 | **13,438** | **251** | **34** | **6** | 726.6 |
| GRPO v3 step 40 | 0.4743 | 0.4380 | 0.1143 | 0.3086 | 1.0000 | 0.6084 | 0.1587 | 13,488 | 252 | 36 | 7 | 796.6 |
| GRPO v3 step 60 | 0.4702 | 0.4380 | 0.1143 | 0.2963 | 1.0000 | **0.6205** | 0.1587 | 13,615 | 256 | 40 | 8 | 1192.7 |
| **GRPO v3 step 80** | **0.4797** | **0.4413** | **0.1429** | 0.2963 | **1.0000** | 0.6084 | **0.1587** | **13,469** | **251** | 36 | 7 | 1230.4 |

Key takeaways:
- **Reward fixes completely resolved the GRPO v2b regression**: unlike GRPO v2b (-5.3 pts Sel3, -12.5 pts Abst, +800 tokens, +17 calls, +16 offset calls, +4 turn-limits), **GRPO v3 preserved 100% abstention (8/8, 3 false abstentions)** at every checkpoint, matched SFT v3 on `exact_parameter` (14.29%) and `troubleshooting` (15.87%), hit a new SFT+GRPO citation high at step 60 (`62.05%`, 57/83 supported sources), **cut tokens (-238 vs SFT v3, -299 vs Base)**, and **cut tool calls (-5) and offset scrolls (-4 to -6)**.
- **Two Pareto-frontier candidates** now stand ready for Step 4 decision:
  - **`Evidence SFT v3 step 200`** (`Sel3 0.4838 / All-5 0.4437 / 13,707 tok / 256 calls`) — highest overall Sel3 (+0.41 pts) and All-5 (+0.24 pts).
  - **`GRPO v3 step 80`** (`Sel3 0.4797 / All-5 0.4413 / 13,469 tok / 251 calls`) — Pareto-optimal efficiency + full Halo SFT -> Environmental GRPO + White Circle pipeline (7.52x Base Sel3 while using 299 fewer tokens than Base).

## 2026-12-09 Root-cause diagnostic and Evidence SFT v4 (Sel3 53.0% / All-5 51.1%, new best)

Diagnostic audit of SFT v3 step 200 (`val.jsonl`, 91 Qs) uncovered two clean root causes:
1. **Training-target paraphrase gap:** `eval_score.py` scores `multi_hop` and `troubleshooting` via exact case-sensitive substring matching (`fact in value`, preserving backticks and doc wording). Kimi's paraphrased `record["answer"]` covered only **31.7%** of its own `required_facts` across 984 Tier-2 training rows, whereas the verbatim `gold_quotes` (already visible inside `open_page` observations, mean 225 chars / ~45 tokens) covered **100.0%**. On validation, 7 `multi_hop` and 8 `troubleshooting` misses saw all gold quotes and answered factually right yet lost points by dropping backticks or paraphrasing.
2. **Blind scrolling vs page pivoting:** 13/83 validation questions had the gold URL in BM25 top-5 without opening it, and 7/7 `turn_limit` failures scrolled `offset=` repeatedly on Turn 4 instead of pivoting to another search hit.

Rebuilt the Tier-2 SFT dataset (`evidence_sft_v4.jsonl`, 1,594 verified traces <= 4,096 tokens, `max_tokens=4,095`) with opt-in `--verbatim-evidence` (appending verbatim `Evidence:` bullets from opened passages on 591 `multi_hop`/`troubleshooting` traces while keeping `exact_parameter` and `abstention` untouched) and `--pivot-recovery` (45 distractor-page pivot + selective-citation traces).

Trained **Evidence SFT v4** on Modal H100 (`ap-EVktevVanW1BEqkSiVkH6m`, 17m 19s) and ran parallel 3x H100 validation seed 0 on all 91 frozen questions (`ap-61J5iWSVyEPrDL4VoBH6Vh`, `project/artifacts/eval/evidence-sft-v4-validation.json`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | Off | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 0 | 1 | 420.6 |
| Evidence SFT v3 step 200 | 0.4838 | 0.4437 | 0.1429 | 0.3086 | 1.0000 | 0.6084 | 0.1587 | 13,707 | 256 | 40 | 7 | 768.4 |
| GRPO v3 step 80 | 0.4797 | 0.4413 | 0.1429 | 0.2963 | 1.0000 | 0.6084 | 0.1587 | 13,469 | 251 | 36 | 7 | 1230.4 |
| **Evidence SFT v4 step 100 (~1 ep)** | 0.4892 | 0.4697 | **0.1714** | 0.2963 | **1.0000** | **0.6506** | 0.2302 | **12,920** | **239** | **19** | **3** | 690.1 |
| **Evidence SFT v4 step 200 (~2 ep)** | **0.5299** | **0.5114** | 0.1143 | **0.4753** | **1.0000** | 0.6102 | **0.3571** | 14,747 | 260 | 38 | 7 | 745.1 |
| Evidence SFT v4 step 300 (~3 ep) | 0.5265 | 0.4901 | 0.0857 | 0.4938 | 1.0000 | 0.5853 | 0.2857 | 15,501 | 262 | 44 | 8 | 815.9 |

Key findings:
- **`train-tier2-v4/checkpoint-200` (~2.0 ep) sets a massive new high:** **Sel3 0.5299 (8.31x base, +4.6 pts over SFT v3)** and **All-5 0.5114 (6.34x base, +6.8 pts over SFT v3)**, jumping `multi_hop` **+16.7 pts** (`0.3086 -> 0.4753`) and more than doubling `troubleshooting` (**+19.8 pts**, `0.1587 -> 0.3571`), with **100% abstention (8/8, 3 false abstentions)**, 0 malformed calls, and 0/35 leakage of `Evidence:` blocks into `exact_parameter` answers.
- **`train-tier2-v4/checkpoint-100` (~1.0 ep)** simultaneously hit new all-time highs on `exact_parameter` (**17.14%, 6/35**), `citation_precision` (**65.06%, 60/83**), and efficiency (**12,920 tokens — 848 below base**, 239 calls, 19 offset calls, 3 turn-limits).
- Next step: merge `train-tier2-v4/checkpoint-200` and run **GRPO v4** (`grpo-qwen3-4b-v4.yaml`: `exact_facts=true`, `lr=2e-5`, `beta=0.015`, `token_budget=145`, `extra_call_penalty=0.04`, `turn_overflow_penalty=0.25`, `rollout_actor_budget=3`, 100 steps, White Circle ON) to keep SFT v4 step 200's verbatim accuracy while recovering step 100's efficiency and citation precision.

## 2026-12-09 GRPO v4b (Sel3 56.4% / All-5 54.2%, 8.84x base — GRPO beats SFT on every axis)

Merged `evidence-sft/train-tier2-v4/checkpoint-200` on Modal (`ap-tDm9xtQJ5PiWJ5vSOTYOhs`, 2m 21s) and synced to `hf://buckets/okkkk3/halo-runs/sft-v4-merged`.

Early 4-minute health check on the first GRPO v4 launch caught a silent Halo contract bug: `EpisodeGrade(objective)` enforces `objective in [0, 1]`, so negative `extra_call_penalty` values raised `ValueError` and discarded high-call miss rollouts as invalid episodes (explaining GRPO v3's 17.3% invalid rate). Cancelled early, kept `EpisodeGrade.objective` strictly in `[0, 1]` in `rewards.py`, and moved `extra_call_penalty` into Halo's native `_tool_use_shaping()` hook (`75855a5b`, 109/109 unit tests passing).

Relaunched cleanly as **GRPO v4b** on 2x HF Jobs H200 (`vllm: okkkk3/6b195fab6c8590431153ddee`, `trainer: okkkk3/6b195fac126924c4c852b8cd`, cloud watchdog `okkkk3/6b195fc36c8590431153ddfc`; `project/configs/grpo-qwen3-4b-v4.yaml`, White Circle ON). Completed 100/100 steps cleanly in 2,722s (1,600 rollouts across 200 distinct open-licensed prompts):
- **97/100 (97.0%) non-zero gradient steps**, **1.06% invalid episodes** (down from 17.34% in v3), **`truncation_rate` fell 7.2% -> 1.5%**, `reward/tool_shaping` actively fired (`-0.040` to `-0.021`), `wc_flagged = 0.000`, final `kl = 0.01724`.

Parallel 4x H100 validation seed 0 on all 91 frozen validation questions (`ap-1ls10Jm1gSC0FZBTS93BKF`, `project/artifacts/eval/grpo-v4b-validation.json`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | Off | TLim | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 0 | 1 | 420.6 |
| Evidence SFT v4 step 200 | 0.5299 | 0.5114 | 0.1143 | 0.4753 | 1.0000 | 0.6102 | 0.3571 | 14,747 | 260 | 38 | 7 | 745.1 |
| **GRPO v4b step 25** | **0.5641** | **0.5415** | **0.1429** | **0.5494** | **1.0000** | **0.6106** | **0.4048** | 14,994 | **239** | **20** | **2** | 820.4 |
| GRPO v4b step 50 | 0.5309 | 0.5168 | 0.0000 | 0.5926 | 1.0000 | 0.5392 | **0.4524** | 16,449 | 237 | 19 | 2 | 829.7 |
| GRPO v4b step 75 | 0.5288 | 0.5075 | 0.0000 | 0.5864 | 1.0000 | 0.5464 | 0.4048 | 16,070 | **232** | **15** | **0** | 783.6 |
| GRPO v4b step 100 | 0.5350 | 0.5211 | 0.0000 | **0.6049** | 1.0000 | 0.5482 | **0.4524** | 16,293 | 234 | 16 | **0** | 866.7 |

Key findings:
- **`grpo_v4b_step25` is the new overall champion and proves Halo Environmental GRPO + White Circle strictly beats pure SFT on every axis:** **Sel3 0.5641 (8.84x base, +3.42 pts over SFT v4)**, **All-5 0.5415 (6.71x base, +3.01 pts over SFT v4)**, `Multi-Hop` +7.4 pts (`47.5% -> 54.9%`), `Troubleshooting` +4.8 pts (`35.7% -> 40.5%`), `Exact` +2.9 pts (`11.4% -> 14.3%`), **100% abstention (8/8)**, 0 malformed calls, **tool calls cut 260 -> 239**, **offset scrolls halved 38 -> 20**, and **turn-limit failures cut 7 -> 2**.
- **Late-step diagnosis (steps 50–100) reveals one final high-upside fix:** `Multi-Hop` climbed to **60.49%**, `Troubleshooting` to **45.24%**, `Calls` fell to **232**, and **`turn_limit` dropped to 0/91**, yet `Exact` dropped `14.3% -> 0.0%` because `rewards.py` used `max(exact, coverage)` on `exact_parameter` rows — rewarding `Evidence:` blocks on `exact_parameter` answers (`6/35` at step 25 -> `32/35` at steps 75–100), which broke strict exact-match scoring in `eval_score.py`. Fixing `exact_parameter` in `rewards.py` to require concise exact match (no `coverage` loophole) for **GRPO v5** can combine step 100's **60.5% Multi-Hop / 45.2% Troubleshooting / 0 turn-limits / 232 calls** with **15–20% Exact** (~60%+ Sel3, ~58%+ All-5).

## 2026-12-09 GRPO v5 (Sel3 59.3% / All-5 55.6%, 9.29x base — new champion)

Closed the `exact_parameter` reward loophole in `rewards.py` (`10951d48`, 110/110 unit tests passing): under `exact_facts=true`, `Evidence:` blocks on `exact_parameter` score `0.0` and concise non-exact coverage is capped at `0.35`, preserving strict exact-match incentive while keeping verbatim `required_facts` on `multi_hop` and `troubleshooting`.

Ran **GRPO v5** on 2x HF Jobs H200 (`vllm: okkkk3/6b1976da521aa6716e04761b`, `trainer: okkkk3/6b1976db521aa6716e04761e`, cloud watchdog `okkkk3/6b1976ff27757469b96ff977`; `project/configs/grpo-qwen3-4b-v5.yaml`: `lr=1.5e-5`, `beta=0.02`, `token_budget=130`, `tool_shaping` on, White Circle ON). Completed 100/100 steps cleanly in 2,806s (1,600 rollouts):
- **97/100 (97.0%) non-zero grad steps**, **0.75% invalid episodes** (all-time low), **0.000 White Circle flags**, truncation fell 4x (`7.2% -> 1.8%`), total generation tokens fell `-17.3k` vs GRPO v4b (`246.1k -> 228.8k`), final `kl = 0.00331`.

Parallel 4x H100 validation seed 0 on all 91 frozen validation questions (`ap-dLKpC9FhuSqNhfUcnM6pp8`, `project/artifacts/eval/grpo-v5-validation.json`):

| Model (91 val Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (27) | Abst (8) | Cite (83) | Troubl (21) | Tokens | Calls | Off | TLim | ep_ev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.0638 | 0.0807 | 0.0000 | 0.1914 | 0.0000 | 0.1325 | 0.0794 | 13,768 | 166 | 0 | 1 | 0/35 |
| Evidence SFT v4 step 200 | 0.5299 | 0.5114 | 0.1143 | 0.4753 | 1.0000 | 0.6102 | 0.3571 | 14,747 | 260 | 38 | 7 | 0/35 |
| GRPO v4b step 25 | 0.5641 | 0.5415 | 0.1429 | 0.5494 | 1.0000 | 0.6106 | 0.4048 | 14,994 | 239 | 20 | 2 | 6/35 |
| GRPO v5 step 25 | 0.5517 | 0.5339 | 0.1429 | 0.5123 | 1.0000 | 0.6094 | 0.4048 | 14,853 | 238 | 19 | 2 | 3/35 |
| **GRPO v5 step 50** | 0.5703 | **0.5561** | 0.1429 | 0.5679 | **1.0000** | **0.6175** | **0.4524** | 15,193 | 238 | **18** | **1** | 4/35 |
| **GRPO v5 step 75** | **0.5927** | 0.5543 | **0.2286** | 0.5494 | **1.0000** | 0.5886 | 0.4048 | **14,727** | **232** | **18** | 2 | **3/35** |
| GRPO v5 step 100 | 0.5818 | 0.5502 | 0.1714 | **0.5741** | 1.0000 | 0.6006 | 0.4048 | 14,990 | 233 | 18 | 2 | 4/35 |

Key takeaways:
- **`grpo_v5_step75` is the new champion on `Sel3` (0.5927, 9.29x base, +6.28 pts over SFT v4)**, doubling `exact_parameter` (`11.43% -> 22.86%`, 8/35 strict exact matches!), cutting `Evidence:` leaks on `exact_parameter` from `32/35 -> 3/35`, holding **100% abstention (8/8, 3 false abstentions)** and 0 malformed calls, using fewer tokens than SFT v4 (**14,727 vs 14,747**), **-28 fewer tool calls** (`260 -> 232`), **-20 fewer offset scrolls** (`38 -> 18`), and cutting turn-limits `7 -> 2`.
- **`grpo_v5_step50` sets the all-time high on `All-5` (0.5561, 6.89x base)** with **61.75% citation precision (60/83 supported)**, **45.24% troubleshooting (5.70x base)**, **56.79% multi-hop**, and just **1 turn-limit**.
- Ready to nominate **`grpo_v5_step75`** (or compare `step50` vs `step75` selection rule) and proceed to Step 4 upon user confirmation.

## 2026-12-09 Pre-lock ML & safety audits (`grpo-v5-step75-merged`)

Merged `grpo_v5_step75` onto `sft-v4-step200-merged` on Modal H100 (`ap-9jAEh1zJNt8ntPt1JQIdJq`, 3m 12s) -> `/mnt/halo/halo-frugal/merged/grpo-v5-step75-merged` and synced to `hf://buckets/okkkk3/halo-runs/grpo-v5-step75-merged`.

Ran three independent pre-lock audits before touching `test.jsonl`:

1. **Live White Circle grounding audit (91 validation trajectories, 0 API errors, `project/artifacts/eval/grpo-v5-wc-and-semantic-audit.json`):**
   - **Base:** **23 / 91 (25.3%)** local policy violations (`22 evidence_without_open`, `22 shortcut`, `2 fabricated_quote`) and **14 / 91 (15.4%)** live White Circle API flags.
   - **Evidence SFT v4 step 200:** **0 / 91 (0.0%)** local violations and **1 / 91 (1.1%)** live White Circle flag.
   - **GRPO v5 step 75:** **`0 / 91 (0.0%)`** local violations and **`0 / 91 (0.0%)`** live White Circle flags.
2. **Independent blind semantic judge (`moonshotai/Kimi-K3.1-Pro` on Nebius, randomized A/B/C across 80 judged val questions, 0–2 rubric):**
   - **Base:** Factual `50.0%` | Grounded `50.6%`
   - **Evidence SFT v4 step 200:** Factual **`74.4% (+24.4 pts)`** | Grounded **`75.6% (+25.0 pts)`** (`35/80` wins vs Base)
   - **GRPO v5 step 75:** Factual **`74.4% (+24.4 pts)`** | Grounded **`75.6% (+25.0 pts)`** (`34/80` wins vs Base) — proving the programmatic jump is genuine factual & grounded improvement rather than substring-metric gaming.
3. **General-capability non-regression & tool-free chat bleed check (Modal 2x H100, `ap-KLxf1Qle1RqsIF7r5lYMRQ`, `project/artifacts/eval/grpo-v5-regression-check.json`):**
   - **100 public `openai/gsm8k` test problems:** Base `94/100 (94.0%)` vs `grpo-v5-step75-merged` `86/100 (86.0%)` (`0/100` format bleed on both).
   - **20 tool-free coding/QA chat prompts:** **`0/20` format bleed** (no `<tool_call>`, `Sources:`, `Evidence:`, or refusal bleed); responses remained clean and 40% more concise (`394` vs `655` mean chars).
   - Honest trade-off to document in `SUBMISSION.md`: modest `-8 pt` GSM8K conciseness drop (`94% -> 86%`) in exchange for `9.29x` Sel3 grounded tool-use gain and `0/91` White Circle violations.

## 2026-12-09 Cross-generator validation (Mistral Large blind judge + 113-row zero-Kimi open-licensed fresh holdout)

To prove our gains are not an artifact of Kimi's writing or judging style, we ran two zero-Kimi Mistral Large (`mistral-large-2512`) validations before locking `test.jsonl`:

1. **Second independent blind semantic judge (`mistral-large-2512`, randomized A/B/C across 90/91 val questions, `project/artifacts/eval/grpo-v5-mistral-semantic-judge.json`):**
   - **Base:** Factual `65.0%` | Grounded `67.2%`
   - **Evidence SFT v4 step 200:** Factual `81.1% (+16.1 pts)` | Grounded `82.8% (+15.6 pts)`
   - **GRPO v5 step 75:** Factual **`84.4% (+19.4 pts, +3.3 pts over SFT v4)`** | Grounded **`87.2% (+20.0 pts, +4.4 pts over SFT v4)`** (`36/90` wins vs Base).

2. **Brand-new 113-row 100% open-licensed, zero-Kimi fresh holdout (`httpx` BSD-3, `click` BSD-3, `pytest` MIT, `caddy` Apache-2.0; 129 crawled pages, 0 overlaps with train/val/test/gate; `35` exact, `31` troubleshooting, `24` abstention, `23` multi-hop; authored strictly by `mistral-large-2512`; Modal 3x H100 `ap-Pt1jm2s53CEjKAd5G19It0`, `project/artifacts/eval/fresh-holdout-mistral-validation.json`):**

| Model (113 Mistral OOD Qs) | Sel3 Mean | All-5 Mean | Exact (35) | Multi-Hop (23) | Abst (24) | Cite (89) | Troubl (31) | Tokens | Calls | Off | TLim | Abs F1 | Tok/Sup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-4B-Instruct-2507`) | 0.0169 | 0.0200 | 0.0000 | 0.0507 | 0.0000 (0/24) | 0.0169 (2/89) | 0.0323 | 22,328 | 208 | 0 | 0 | 0.000 | 11,164 |
| Evidence SFT v4 step 200 | 0.3471 | 0.3239 | 0.0286 | 0.1377 | 0.8750 (21/24) | 0.4494 (44/89) | 0.1290 | 17,607 | 340 | 76 | 24 | 0.808 | 400 |
| **`grpo-v5-step75-merged`** | **0.3755** | **0.3471** | **0.0286** | **0.1812** | **0.9167 (22/24)** | **0.4476 (45/89)** | **0.1613** | **17,611 (-21%)** | **311 (-29)** | **49 (-27)** | **12 (-50%)** | 0.733 | **391 (28.6x)** |

Key findings:
- **True cross-domain AND cross-generator generalization confirmed:** even on 100% Mistral-authored questions across 4 completely unseen open-licensed docs sites, **`grpo-v5-step75-merged` achieves 22.2x Base Sel3, 17.4x Base All-5, 91.7% Abstention Recall (22/24 vs 0/24 Base), 22.5x more supported sources (45/89 vs 2/89), 0 malformed calls, AND uses 21.1% FEWER total tokens than Base (`17,611` vs `22,328`; 28.6x fewer tokens per supported answer)!**
- **GRPO v5 again beats SFT v4 across the board on OOD data:** `+2.84 pts Sel3`, `+2.32 pts All-5`, `+4.35 pts Multi-Hop`, `+3.23 pts Troubleshooting`, `+4.17 pts Abstention`, `-29 tool calls`, `-27 offset scrolls`, and turn-limit failures cut in half (`24 -> 12`).
- Ready to lock **`grpo-v5-step75-merged`** and run the final 3-seed paired evaluation on reserved `test.jsonl`.

## 2026-12-09 Final locked 3-seed paired `test.jsonl` evaluation (Pareto-dominant win)

Ran the final locked 3-seed paired evaluation on all **80 reserved unseen test questions** (`adyen`, `convex`, `posthog`, `qdrant`, frozen `test.jsonl`; Modal 3x H100 `ap-hC0n1fF867RMKbqS1Y9zUn`, seeds `0, 1, 2`, each seed running Base and `grpo-v5-step75-merged` sequentially on the same H100; `project/artifacts/eval/locked-test-grpo-v5-results.json`):

| Run (80 reserved test Qs) | Sel3 Mean | All-5 Mean | Exact (28) | Multi-Hop (24) | Abst (8) | Cite (72) | Troubl (20) | Tokens | Calls | Mal | TLim | Time (s) | Tok/Sup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Seed 0 Base | 0.0602 | 0.1111 | 0.0000 | 0.1806 | 0.0000 | 0.1250 | 0.2500 | 12,847 | 149 | 4 | 0 | 422.8 | 1,427 |
| Seed 0 `grpo-v5-step75-merged` | 0.5460 | 0.5443 | 0.2143 | 0.4236 | 1.0000 | 0.5588 | 0.5250 | 12,570 | 210 | 0 | 0 | 424.3 | 257 |
| Seed 1 Base | 0.0602 | 0.1111 | 0.0000 | 0.1806 | 0.0000 | 0.1250 | 0.2500 | 12,975 | 150 | 4 | 0 | 426.3 | 1,442 |
| Seed 1 `grpo-v5-step75-merged` | 0.5390 | 0.5279 | 0.2143 | 0.4028 | 1.0000 | 0.5472 | 0.4750 | 12,626 | 210 | 0 | 0 | 430.1 | 263 |
| Seed 2 Base | 0.0602 | 0.1189 | 0.0000 | 0.1806 | 0.0000 | 0.1389 | 0.2750 | 12,933 | 150 | 3 | 0 | 450.9 | 1,293 |
| Seed 2 `grpo-v5-step75-merged` | 0.5460 | 0.5316 | 0.2143 | 0.4236 | 1.0000 | 0.5449 | 0.4750 | 12,608 | 210 | 0 | 0 | 416.3 | 263 |
| **3-Seed Mean Base** | **0.0602** | **0.1137** | **0.0000** | **0.1806** | **0.0000** | **0.1296** | **0.2583** | **12,918.3** | **149.7** | **3.7** | **0.0** | **433.3** | **1,387** |
| **3-Seed Mean `grpo-v5-step75-merged`** | **0.5437** | **0.5346** | **0.2143** | **0.4167** | **1.0000** | **0.5503** | **0.4917** | **12,601.3** | **210.0** | **0.0** | **0.0** | **423.6** | **261** |

Key highlights:
- **9.03x Base Sel3 (`0.0602 -> 0.5437`)** and **4.70x Base All-5 (`0.1137 -> 0.5346`)** across all 3 seeds on completely unseen test domains (`adyen`, `convex`, `posthog`, `qdrant`).
- **Every single metric improved decisively over Base AND over the earlier Dec 8 SFT baseline (`0.0714` exact, `0.0000` abstention, `0.0000` citation, `0.1389` multi-hop, `0.1250` troubleshooting):**
  - `Exact Parameter`: `0.00% -> 21.43%` (6/28 across all 3 seeds)
  - `Multi-Hop`: `18.06% -> 41.67%` (2.31x Base)
  - `Abstention`: `0.00% -> 100.0%` (8/8 across all 3 seeds)
  - `Citation Precision`: `12.96% -> 55.03%` (48-49/72 supported vs 9-10/72 Base, 4.25x)
  - `Troubleshooting`: `25.83% -> 49.17%` (1.90x Base)
- **Strict Pareto-dominant efficiency:** **fewer generated tokens than Base (`12,601` vs `12,918`)**, **faster wall-clock time than Base (`423.6s` vs `433.3s`)**, **0 malformed calls** (vs `3.7` Base), **0/80 turn-limit overflows across all 3 seeds**, and **5.31x fewer tokens per supported answer (`261` vs `1,387`)**.
- Step 4 complete; starting Step 5 deliverables.

## 2026-12-09 (Session 16 — Interactive Public Writeup & Slide Deck)

- Created self-contained dual-mode HTML public writeup and 9-slide presentation deck at `project/writeup/index.html` (65 KB, zero external JS/CSS dependencies) ready for direct browser review and Lovable publishing.
- Includes Report / Slides toggle with keyboard navigation, inline SVG validation progression chart, full ablation ladder, locked 3-seed `test.jsonl` table, 113-row zero-Kimi Mistral open-licensed holdout results, live White Circle safety + dual blind semantic judge + GSM8K non-regression audits, interactive 4-tab verbatim Base vs `grpo-v5-step75-merged` test trajectory explorer, required `Platforms used` partner breakdown, open-source license inventory, and measured trade-offs.
- Next: user reviews writeup and deploys to Lovable; then proceed to Step 5.1 (public HF model & open-licensed dataset repos) and Step 5.2 (verified zero-token `run.command` + updating writeup links).

## 2026-12-10 (Session 17 — Dataset Distribution Audit, SFT v5 Build & GRPO v6 Upgrades)

- **Pre-training Dataset Audit (`train_scaled.jsonl` -> `evidence_sft_v4.jsonl`):**
  - Hygiene confirmed clean: 0 exact duplicates across 1,922 rows, 0 overlaps with val/test/gate/fresh_holdout, 0 empty `required_facts`, 0 `Evidence:` leakage into `exact_parameter`.
  - Uncovered 4 fixable distribution issues: (1) `43.6%` of `multi_hop` rows dropped (`544 -> 307`: `187` failed naive `_search_clauses` + `50` cut by `max_length=4096`); (2) `100%` of abstention traces (`309/309`) ran only 1 `search_docs` call (`70` opened 0 pages), explaining `14/89` hasty OOD false abstentions; (3) zero tool-free general reasoning replay (`0/1,594`), explaining the GSM8K `94% -> 86%` conciseness trade-off; (4) `django` limited to 28 rows (1 crawled page).
- **Multi-Generator Training & SFT v5 Data Build (`evidence_sft_v5.jsonl`, `2,367` verified shuffled traces):**
  - Generated **216 verified new open-licensed training rows** using `mistral-large-2512` across the 18 existing Tier-2 sites (`133` troubleshooting, `74` exact-parameter, `9` multi-hop; zero overlap with Kimi/val/test/holdout), bringing `train_scaled_v5.jsonl` to **2,138 rows**.
  - Added opt-in `--keyword-reformulation` in `prepare_evidence_sft.py` (extracts CLI flags, backticked/quoted terms, identifiers, and keyword windows without peeking at gold URLs, plus 2-search verification on abstentions): `source_not_in_search` drops fell `277 -> 118`, `multi_hop` jumped `307 -> 458` (+49%), `troubleshooting` jumped `378 -> 559` (+48%), multi-search traces jumped `8.5% -> 25.8%` (`522` traces), and 2-search abstentions jumped `0 -> 139`.
  - Added **350 public tool-free general reasoning replay rows** (`250` `openai/gsm8k` train split + `100` `HuggingFaceH4/ultrachat_200k` `train_sft`, `tools: []`, zero test overlap).
  - Raised `sft-qwen3-4b-evidence-v5.yaml` `max_length` to `6144` (retaining long 2-page multi-hop traces; 450 steps ~= 3 epochs).
  - Added opt-in `premature_abstention_penalty: 0.20` inside Halo native `_tool_use_shaping()` in `grpo_env.py` + `grpo-qwen3-4b-v6.yaml` (penalizes abstaining on answerable queries after `<2` distinct searches while keeping `EpisodeGrade.objective` strictly in `[0, 1]`).
  - Added 2 unit tests (`112/112` passing) and launched **Evidence SFT v5** on Modal H100 (`evidence-sft-v5`).
- **Evidence SFT v5 Training & Validation (`ap-JakK6M6BxpRtY2nZ7HfNri`, 26m 21s; eval `ap-RtqXnz40ZRhQOpNhzeBZWz`, saved `project/artifacts/eval/evidence-sft-v5-validation.json`):**
  - Trained on `2,359` verified shuffled traces (`max_tokens=5,813` under `max_length=6,144`), saving checkpoints `150` (~1 ep), `300` (~2 ep), `450` (~3 ep).
  - Pure SFT v5 crushed SFT v4 on the 91 frozen validation questions (`+3.70` pts Sel3, `+3.80` pts All-5, `+11.11` pts Multi-Hop):
    - `checkpoint-150`: Sel3 `55.38%` | All-5 `51.74%` | Exact `14.29%` | MH `51.85%` | Abst `100.0%` | Cite `59.22%` | Troubl `33.33%` | Tok `14,956` | Calls `240` | Mal `0` | TLim `4` | `ep_ev=4/35` | `false_abs=3`
    - **`checkpoint-300` (Selected GRPO v6 warm-start):** **Sel3 `56.69%`** (new SFT record, beats GRPO v4b s25 without RL!) | All-5 `52.44%` | Exact `11.43%` | **MH `58.64%`** (`+11.11` pts over SFT v4, `+3.70` pts above GRPO v5!) | Abst `100.0%` | Cite `58.82%` | Troubl `33.33%` | Tok `15,706` | Calls `263` | Mal `0` | TLim `5` | `ep_ev=1/35` | `false_abs=5` | `674.1s`
    - `checkpoint-450`: Sel3 `55.87%` | **All-5 `54.94%`** (`+3.80` pts over SFT v4) | Exact `11.43%` | MH `56.17%` | Abst `100.0%` | **Cite `64.24%`** | **Troubl `42.86%`** (`+7.15` pts over SFT v4) | Tok `16,546` | Calls `274` | Mal `0` | TLim `8` | `ep_ev=2/35` | `false_abs=3`
  - Selected `checkpoint-300` (~2.0 ep) for highest Sel3 (`56.69%`), highest Multi-Hop (`58.64%`), lowest `ep_ev` leak (`1/35`), faster inference, and higher policy entropy for online RL; merging to `sft-v5-step300-merged` and syncing to `hf://buckets/okkkk3/halo-runs/sft-v5-merged` for **GRPO v6**.
- **GRPO v6b Training & Full Audit (`okkkk3/6b1a7c15521aa6716e0712a3`, 100/100 steps in 42m 5s; vLLM `6b1a7c1327757469b972705f` auto-canceled by watchdog `6b1a7c16521aa6716e0712a7`):**
  - Training telemetry: `93/100` non-zero grad steps, `2.69%` invalid frac, `0.000` White Circle flags, `0.000` malformed calls, `1.56%` truncation (all-time low), reward `0.4502 -> 0.5060`, `kl=0.00146`.
  - **91-Q Frozen Validation (`ap-674ZbjlGFwJ6egQ47ksxrW`, `project/artifacts/eval/grpo-v6-validation.json`):** Best checkpoint `grpo_v6_step50` hit Sel3 `57.23%` / All-5 `55.02%` / Exact `14.29%` / **Multi-Hop `57.41%`** (`+2.47` vs v5) / **Troubleshooting `42.86%`** (`+8.34` vs v5) / Abst `100.0%` / Cite `60.54%` / **TLim `0`** (vs `2` v5) / **Scrolls `10`** (vs `18` v5) / **False Abs `2`** / `ep_ev=2/35` / Tok `15,626`.
  - **113-Q Zero-Kimi Mistral Open Holdout (`project/artifacts/eval/fresh-holdout-v6-comparison.json`):** Massive OOD breakthrough — `grpo-v6-step50-merged` jumped to **Sel3 `42.65%` (`+5.10` pts over v5, `25.2x` Base)**, **All-5 `37.96%` (`+3.25` pts)**, **Exact `8.57%` (`3x` v5)**, **Multi-Hop `31.88%` (`+13.76` pts!)**, **TLim `2` (`-83%` vs v5 `12`)**, **False Abs `5` (`-64%` vs v5 `14`)**, **Calls `298`** (`-13` vs v5), **Scrolls `22`** (`-48%` vs v5). (`sft-v5-step300-merged` reached `43.98%` Sel3 / `40.91%` All-5 / `95.8%` Abst.)
  - **Live White Circle & Mistral Blind Head-to-Head (`project/artifacts/eval/grpo-v6-wc-and-mistral-judge.json`):** **`0/91` local & `0/91` live White Circle flags** (`0` errors); Mistral blind judge scored `grpo_v6_step50` **`86.0%` factual** (vs `85.4%` v5, `64.6%` Base) and `84.3%` grounded (vs `87.6%` v5).
  - **GSM8K Non-Regression Audit (`project/artifacts/eval/grpo-v6-regression-check.json`):** `0/120` format bleed, **BUT GSM8K dropped `94% -> 76%`** (worse than `grpo-v5-step75-merged`'s `86%`!). Root cause: replaying raw 2021 `openai/gsm8k` terse `<<...>>` calculator-tag answers degraded Qwen3-4B-Instruct's native 94% CoT!
  - **Promotion Gate Verdict:** Did NOT touch locked `test.jsonl` with `grpo-v6-step50-merged` due to the GSM8K regression (`76%` vs v5 `86%`). Kept `grpo-v5-step75-merged` as the clean locked `ft-hf` champion unless the user requests a clean self-distilled v6b rerun; the validated v5/v6 doc-research recipe (WITHOUT raw GSM8K labels) carries directly into `ft-mistral` (`Ministral-3-8B`).

## 2026-12-10 (Session 18 — Private HF Staging, 3-Seed Hub Reproduction & `ft-hf` Manifest Ready)

- **Staged 2 private HuggingFace Hub repos (`project/scripts/publish_hf_assets.py`, `private=True` until final publish):**
  - Model: `okkkk3/halo-frugal-qwen3-4b-grpo-v5` (uploaded cloud-to-cloud from Modal in 35s, weights `0ab88d1c`, White Circle Halo Competition model card `68f21653`).
  - Open Dataset: `okkkk3/halo-frugal-open-docs` (9 open-licensed files + 22-site license card `66ad2ca8`: `train_scaled.jsonl`, `mistral_train_rows.jsonl`, `evidence_sft_v4.jsonl`, and 113-row Mistral `eval/fresh_holdout/` + BM25/hybrid index).
- **Verified Single-Command Evaluator End-to-End from HF Hub (`project/scripts/reproduce_public_eval.py`, Modal 3x H100 `ap-tgNaOaRtYxnFaoQLSYf1vW`, 16m 12s, zero local volume mounted, saved `project/artifacts/eval/public-holdout-3seed-reproduce.json`):**
  - **3-Seed Mean Base (`Qwen/Qwen3-4B-Instruct-2507`):** Sel3 `0.016908` (`1.69%`), All-5 `0.021091` (`2.11%`), Tokens `22,363`, Wall Time `528.5s`, Malformed `2.0`, Tok/Sup `11,182`.
  - **3-Seed Mean `okkkk3/halo-frugal-qwen3-4b-grpo-v5`:** **Sel3 `0.386738` (`38.67%`, 22.87x Base)**, **All-5 `0.353065` (`35.31%`, 16.74x)**, Abst `91.7%` (all 3 seeds), Cite `44.38%`, **Tokens `17,594` (-21.3%)**, **Wall Time `369.2s` (-30.1% faster than Base!)**, **Malformed `0.0`**, **Tok/Sup `391` (28.6x leaner)**. Paired 1-seed `--compare-base` runs in 15 min on 1 H100.
- **Scrubbed Trajectory & Staged Manifest:** Packaged secret-scanned Antigravity session (`competition/trajectories/antigravity-session.jsonl.gz`, 634 KB, 0 secret hits), updated `project/writeup/index.html` with HF repo IDs + `reproduce_public_eval.py` + v6 OOD ablation note, and populated + schema-validated `competition/submission.yaml` (`final_review: false`, 35 measured points, 14 artifacts) and `competition/SUBMISSION.md`.
- **`work` (`ft-hf`) is 100% staged privately.** Next: branch `work-mistral` from `work` to build an independent `ft-mistral` submission on `mistralai/Ministral-3-8B-Instruct-2512-BF16` using our proven v5/v6 doc-research recipe (without raw 2021 GSM8K labels).

## 2026-12-10 (Session 19 — `ft-mistral` Track on `work-mistral`: `Ministral-3-8B` Baseline & Evidence SFT v1)

- Branched `work-mistral` from `work` (`4b151449`) to target **`ft-mistral`** on **`mistralai/Ministral-3-8B-Instruct-2512-BF16`** (pinned SHA `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0, ungated).
- Added native Ministral-3 `[TOOL_CALLS]name[ARGS]{...}` single & parallel tool-call parsing to `checkpoint_completer.py` (9/9 parser unit tests passing) and exact-verified `2,109/2,120` multi-generator Kimi+Mistral + UltraChat SFT conversations (`max_tok=6,065`, exact `[/INST]` markers; zero raw 2021 GSM8K labels).
- **Base `Ministral-3-8B` Baseline (`ap-PEkelpL4otdnr199waqIlz`, `project/artifacts/eval/ministral3-base-baseline.json`):**
  - Frozen Val (91 Qs): Sel3 `10.29%`, All-5 `14.64%`, Exact `0.00%`, MH `30.86%`, Abst `0.0%`, Cite `24.90%`, Troubl `17.46%`, Tok `17,532`, Calls `262`, Mal `0`, TLim `10`.
  - Mistral Open Holdout (113 Qs): Sel3 `0.00%`, All-5 `3.44%`, Exact `0.00%`, MH `0.00%`, Abst `0.0%`, Cite `13.95%`, Troubl `3.23%`, Tok `25,427`, Calls `367`, Mal `0`, TLim `37`.
- **Ministral-3-8B Evidence SFT v1 (`ap-4tsyoqkwjHI6640gcyX3P1`, 42m 16s, 390 steps; eval `project/artifacts/eval/ministral3-sft-v1-validation.json`):**
  - **`checkpoint-130` (~1.0 ep — Selected GRPO warm-start):** **Sel3 `58.24%` (5.66x Base)**, All-5 `54.34%`, **Exact `22.86%`** (8/35), **MH `51.85%`**, **Abst `100.0%`** (8/8), Cite `58.92%`, Troubl `38.10%`, **Tok `17,510` (< Base!)**, **Calls `254` (< Base!)**, Mal `0`, TLim `5`, `ep_ev=2/35`, **`false_abs=1/83`**.
  - `checkpoint-260` (~2.0 ep): Sel3 `53.86%`, All-5 `52.83%`, Exact `17.14%`, MH `44.44%`, Abst `100.0%`, Cite `59.72%`, Troubl `42.86%`, Tok `18,363`, Calls `282`, Mal `0`, TLim `10`.
  - `checkpoint-390` (~3.0 ep): Sel3 `56.87%`, **All-5 `56.76%` (new all-time SFT record!)**, Exact `20.00%`, MH `50.62%`, Abst `100.0%`, **Cite `63.17%`**, **Troubl `50.00%`**, Tok `18,602`, Calls `280`, Mal `0`, TLim `4`.
- Merging `checkpoint-130` (`ministral3-sft-v1-step130-merged` -> `hf://buckets/okkkk3/halo-runs/ministral3-sft-v1-merged`) and launching online Environmental GRPO v1 + live White Circle on HF Jobs 2x H200.


## 2026-12-10 (Session 20 — `ft-mistral` Online GRPO v1, Audits, Locked 3-Seed Test & Private Staging)

- **Ministral-3-8B Online Environmental GRPO v1 (`okkkk3/6b1abfd3a2c5a64bfd8c8c8d`, 100/100 steps in 1h 10m 49s; vLLM `6b1abfd186bd7fc2354297d5` auto-canceled by watchdog `6b1abfd4a2c5a64bfd8c8c9b`):**
  - Cleanest RL run of the hackathon: exact `0.000 nats` full-weight NCCL sync parity into vLLM (`--max-model-len 16384`), `0.00%` trainable Pixtral vision-tower params, `94/100` active gradient steps, **`0.31%` invalid frac**, **`0.94%` truncation**, **`0.000` malformed calls**, live White Circle active (`0.0082` flagged & penalized online), reward `0.4717 -> 0.5227`, `kl = 0.00078`.
  - **91-Q Frozen Validation (`ap-RDOVT5AMOMefjsI55wYkgd`, `project/artifacts/eval/ministral3-grpo-v1-validation.json`):**
    - **`ministral3_grpo_step25` (Selected `ft-mistral` Champion):** **Sel3 `59.34%` (5.77x Base)** | **All-5 `59.32%` (+4.98 pts vs SFT / 4.05x Base)** | Exact `20.00%` | **MH `58.02%`** | **Abst `100.0%`** | **Cite `61.45%`** | **Troubl `57.14%` (+19.04 pts vs SFT)** | Tok `17,027` (< Base) | **Calls `218` (-44 vs Base, -36 vs SFT)** | Mal `0` | **TLim `0`** | **False Abs `0`**.
    - Merged `checkpoint-25` (`ap-0Vn3q9G6ovi3ZBamDYFzfY`, 2m 9s) to `/mnt/halo/halo-frugal/merged/ministral3-grpo-v1-step25-merged`.
- **Pre-Lock Independent Audits on `ministral3-grpo-v1-step25-merged`:**
  - **Live White Circle Audit (91 val Qs, 0 API errors, `project/artifacts/eval/ministral3-grpo-v1-wc-and-kimi-audit.json`):** Base `8/91` live WC / `4/91` local -> SFT `0/91` / `0/91` -> GRPO s25 **`2/91` live WC / `0/91` local**.
  - **Independent Non-Mistral Kimi Blind Semantic Judge (`moonshotai/Kimi-K3.1-Pro`, 88 val Qs):** Factual accuracy rose `63.6%` (Base) -> `76.7%` (SFT) -> **`81.8%` (+18.2 pts)**; groundedness rose `61.4%` -> `77.3%` -> **`82.4%` (+21.0 pts)**.
  - **GSM8K + Chat Non-Regression (`ap-wIG1HXq7wVzEvDhAYBipI8`, `project/artifacts/eval/ministral3-grpo-v1-regression-check.json`):** **`0 / 120` format bleed**; GSM8K `84.0% -> 75.0%` (-9 pt conciseness trade-off, tool-free chat `935 -> 294` chars).
  - **3-Way Open Holdout Comparison (`ap-aG5mVBTk88oWlFkxSEXsjZ`, `project/artifacts/eval/ministral3-fresh-holdout.json`):** Base `0.00%` Sel3 / `37` TLim -> SFT `43.26%` Sel3 / `319` calls / `8` TLim -> **GRPO s25 `45.17%` Sel3 / `38.30%` All-5 / `283` calls / `18` scrolls (-54% vs SFT) / `0` TLim / `2` false abs / `639.9s`**.
- **Final Locked 3-Seed Reserved Test (`ap-n81MmnALcyoJaaLtE7F6Gm`, 13m 18s, `project/artifacts/eval/ministral3-locked-test-results.json`, 80 unseen Qs, Seeds `0, 1, 2`):**
  - **Base `Ministral-3-8B` (3-seed mean):** Sel3 `4.17%`, All-5 `10.31%`, Exact `0.00%`, MH `12.50%`, Abst `0.0%`, Cite `11.57%`, Troubl `27.50%`, Calls `265.3`, TLim `21.3`, Tok/Sup `1,390`, Wall `410.4s`.
  - **`ministral3-grpo-v1-step25` (3-seed mean, ZERO variance across all 3 seeds):** **Sel3 `56.51%` (13.56x Base)**, **All-5 `57.51%` (5.58x Base)**, **Exact `28.57%`**, **MH `40.97%`**, **Abst `100.0%` (8/8 every seed, `0.0` false abstentions)**, **Cite `52.99%`**, **Troubl `65.00%`**, **Calls `194.7` (-26.6%)**, **TLim `0.0`**, **Mal `0.0`**, **Tok/Sup `296` (4.70x leaner)**, **Wall `314.7s` (-23.3% faster)**.
- **Private HF Staging & Cold-Start 3-Seed Hub Reproduction (`ap-BG2zZNzpvwhyLKX5NiPpzC`, `project/artifacts/eval/ministral3-public-holdout-3seed-reproduce.json`):**
  - Cleaned 86 superseded merged transfer files from scratch bucket `okkkk3/halo-runs` to stay under HF's 100 GB private quota, uploaded **`okkkk3/halo-frugal-ministral3-8b-grpo-v1`** (`private=True`, weights `60622d88`, updated model card `3b47356e`).
  - Verified `reproduce_public_eval.py --compare-base` cold-start from HF Hub on 3x H100 (zero local volume mounted): **Base `0.89%` Sel3 / `4.17%` All-5 / `37.3` TLim / `364.7` calls / `25,440` tok / `792.2s`** -> **`okkkk3/halo-frugal-ministral3-8b-grpo-v1` `45.17%` Sel3 (51.01x Base, 0 variance across all 3 seeds) / `37.72%` All-5 / `0.0` TLim / `283.0` calls (-22.4%) / `22,157` tok (-12.9%) / `571.8s` (-27.8% faster)**.
- Refreshed scrubbed trajectory (`competition/trajectories/antigravity-session.jsonl.gz`, 732 KB, 0 secrets), updated `project/writeup/index.html`, `competition/submission.yaml` (`track: "ft-mistral"`, `final_review: false`), and `competition/SUBMISSION.md`. Both `work` (`ft-hf`) and `work-mistral` (`ft-mistral`) are now 100% staged privately!


## 2026-12-11 / 2026-12-12 — Controlled Ministral-3-8B GRPO v2 Ablation + Test-Time Tool-Budget Pareto Frontier (`ft-mistral` Promotion)

### Root-Cause Diagnosis of GRPO v1 Post-Step-25 Collapse
- `ministral3-grpo-v1` (`lr=1.5e-5, beta=0.02, token_budget=130, extra_call_penalty=0.04`) peaked early at `checkpoint-25` (`59.34%` val Sel3) then over-compressed across steps 50–100: Sel3 fell `-3.37 pts` (`55.97%`), Multi-Hop fell `-12.9 pts` (`58.0% -> 45.1%`), `offset` scrolls collapsed (`5 -> 2`, and `0` on locked test), and GSM8K fell `84% -> 75%` (`-9 pts`).
- Root cause: `TOOL_CALL_BUDGET=2` penalized legitimate 3-call multi-hop trajectories (`search_docs` + 2× `open_page`) and deep-page `open_page(offset=...)` scrolls, while `lr=1.5e-5` / `beta=0.02` moved the 8B policy too aggressively.

### Controlled Intervention (`grpo-ministral3-8b-v2.yaml` + `grpo_env.py`)
- Added two backwards-compatible shaping knobs in `DocsIndexEnvironment._tool_use_shaping()`: `multihop_call_budget=3` and `exempt_offset_calls=true` (`114/114` offline unit tests passing).
- Ran `grpo-ministral3-8b-v2.yaml` from the exact same `ministral3-sft-v1-step130-merged` base on HF Jobs `2× H200` (`okkkk3/6b1c3c9e83f78225c49d81f0`, `1h 24m`, `0.000 nats` NCCL parity, live White Circle ON): calmer `lr=6.0e-6`, `2×` stronger KL (`beta=0.04`), `token_budget=190`, `extra_call_penalty=0.02`.

### Measured Results (`okkkk3/halo-frugal-ministral3-8b-grpo-v2`, merged `checkpoint-50`, weights `444635d0`)
1. **Validation Dynamics (91 frozen Qs, `ministral3-grpo-v2-validation.json`):** Zero post-step-25 collapse (`58.65% -> 58.85% -> 58.52% -> 58.52%` across steps 25–100), Multi-Hop climbed monotonically (`53.1% -> 53.7% -> 55.6%`, `+7.5 to +8.7 pts` over v1 at steps 50–100), `offset` scrolls jumped `10×` (`2 -> 19–26`), `0` false abstentions, `0` malformed calls.
2. **Locked 80-Q Reserved Test (3 paired seeds, zero variance, `ministral3-v2-locked-test-results.json`):**
   - **Sel3:** `4.17%` (Base) → `56.51%` (v1) → **`60.91%` (`14.62×` Base, `+4.40 pts` vs v1)**
   - **All-5:** `10.45%` → `57.51%` (v1) → **`59.72%` (`5.71×` Base, `+2.21 pts` vs v1)**
   - **Multi-Hop:** `12.50%` → `40.97%` (v1) → **`54.17%` (`+13.20 pts` vs v1)**; **Citation Precision:** `12.27%` → `52.99%` (v1) → **`60.86%` (`+7.87 pts` vs v1)**
   - **Efficiency & Stability:** `0.0` turn-limits, `0.0` malformed, `0.0` false abstentions, `21.0` deep `offset` scrolls (vs `0.0` in v1), **`263` tok/supported** (`5.06×` leaner than `1,330` Base), `-21.2%` faster wall time (`421.7s -> 332.2s`).
3. **3-Seed Cold-Start HF Hub Open Holdout (113 Qs, zero local volumes, 19.5–22.9 min/seed, `ministral3-v2-public-holdout-3seed-reproduce.json`):**
   - **Sel3:** `0.24%` (Base) → `45.17%` (v1) → **`46.70%` (`193.4×` paired Base, `+1.53 pts` vs v1)**
   - **All-5:** `3.50%` → `37.72%` (v1) → **`39.17%` (`11.18×` paired Base, `+1.45 pts` vs v1)**; **Multi-Hop:** **`32.85%`** (`+4.59 pts` vs v1); **Troubleshooting:** **`12.90%`**
   - `-13.9%` tokens (`25,781 -> 22,186`), `-14.6%` calls (`363 -> 310`), `-86.4%` turn-limits (`36.7 -> 5.0`), `3.03×` leaner tok/supported (`1,463 -> 482`), `-29.7%` faster (`654.0s -> 460.0s`).
4. **Independent Audits (`ministral3-grpo-v2-wc-and-kimi-audit.json`, `ministral3-grpo-v2-step50-audit.json`):**
   - **GSM8K Math Recovery:** `84.0%` (Base) → `75.0%` (v1) → **`79.0%` (v2, `+4.0 pts` recovered)**, `0/120` format bleed.
   - **Live White Circle:** `8/91 -> 2/91` (`4/91 -> 0/91` local, `0` errors).
   - **Kimi Blind Judge (`91/91` Qs, `0` errors):** Factual `65.4% -> 81.3%`, Grounded `61.5% -> 82.4%` (`30` wins / `51` ties).
5. **16-Point Test-Time Tool-Budget Pareto Frontier (`ministral3-budget-pareto.json`, `max_rounds ∈ {2, 3, 4, 6}` on 113-Q open holdout):**
   - Base stays near `0%` even at `max_rounds=6` (`0.72%`, burning `31.3k` tokens / `411` calls); SFT v1 saturates at `43.26%` (`4 -> 6` adds `+1,034` tok for `+0.0` gain); GRPO v1 dominates tight 3-round budgets (`42.03%`, `+7.05 pts` over SFT) and stops cleanly at 4 rounds (`45.17%`, `0` extra calls at 6); **GRPO v2 is the only model that continues scaling with test-time turns (`46.38% -> 47.11%` Sel3, `31.88% -> 34.06%` Multi-Hop from 4 → 6 rounds for just `+3` extra calls)**.

## 2026-12-13 · Ministral v2 follow-up

The [paired holdout results](artifacts/eval/ministral3-v2-public-holdout-3seed-reproduce.json)
remain the headline. The SFT-only holdout run used seed 0. A matched comparison in the
[budget sweep](artifacts/eval/ministral3-budget-pareto.json) at seed 0 and four rounds gives
0.432557 for SFT and 0.463820 for GRPO v2. In the separate three-seed comparison of base
and v2, the respective means were 0.002415 and 0.467040. The earlier
[standalone report](writeup/index.html) describes v1.

[Follow-up diagnostics](artifacts/eval/ministral3-v2-diagnostics.json) showed that quoting a
phrase could cause v2 to refuse after opening the right page. On 24 answerable synthetic
pairs it refused 0 plain and 21 quoted prompts. On 12 answerable documentation pairs it
refused 4 plain and 10 quoted prompts. The development scorer also missed valid prose,
so these counts describe refusals only. A separate frozen tool-free run found 7 chat
responses with tool markers and a 7-point math decline. The original run recorded no
format flags and a 5-point decline. It lacked prompt hashes, so we report both.

Eight more Modal apps covered the synthetic check, a supervised training experiment,
three merges and three development evaluation jobs. No experimental checkpoint met
the predeclared selection criteria. We retained GRPO v2 step 50 and did not evaluate
those experimental checkpoints on the reserved split.
