# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0)
- Category (optimization tracks): none (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`, `nebius`, `modal`, `lovable`
- Team lead: `@olegkhomenko`
- Branch of the public fork that holds the final code: `work-mistral`

## What changed and why

Out of the box, `Ministral-3-8B-Instruct-2512-BF16` stalls into turn-limit failures on multi-turn technical documentation lookup (`36.7/113` on the open holdout, `22.7/80` on the reserved test) and never abstains when documentation does not support an answer (`0/24` and `0/8`). **Halo-Frugal (`ft-mistral`)** post-trains `Ministral-3-8B` inside White Circle Halo 1.3.0 in two stages over a local BM25/hybrid docs environment (`search_docs`, `open_page`) with native `[TOOL_CALLS]name[ARGS]{...}` single and parallel tool parsing:

1. **Dataset preparation:** Packaged in `okkkk3/halo-frugal-open-docs` with SHA-256 checksums (`checksums.json`): `train/ministral3_sft_v1.jsonl` (`2,109` verified conversations: `2,009` multi-turn doc traces from Kimi + Mistral rows across 18 open-licensed sites + `100` clean `HuggingFaceH4/ultrachat_200k` tool-free rows, 0 GSM8K rows), `train/train_scaled_v5.jsonl` (`2,138` GRPO prompts), and `train/index/train/` (`1,065` indexed pages).
2. **Stage 1 — Evidence SFT (`project/configs/sft-ministral3-8b-evidence-v1.yaml`, `seed=42`):** Language-model-only regex LoRA (`r=64, alpha=128`, Pixtral vision tower frozen at `0.00%` trainable, `assistant_message_template: "[/INST]"`, `use_liger_kernel: false`, `max_length: 6144`) on `train/ministral3_sft_v1.jsonl`. Provides the primary jump from Base (driving `+47.95 pts` of the validation Sel3 gain and `+43.02 pts` of the holdout Sel3 gain).
3. **Checkpoint selection & Stage-1 merge:** Selected `checkpoint-130` on the 91-Q validation split and merged into `bfloat16` via Halo's `scripts/after_training/merge_peft_adapters.py --base_revision fb3313d27dd71163eb24636a1845883489b542f2`.
4. **vLLM rollout server + Stage 2 — Calibrated Environmental GRPO v2 (`project/configs/grpo-ministral3-8b-v2.yaml`, `seed=42`):** Served Stage-1 merged weights in vLLM (`--tool-call-parser mistral --max-model-len 16384 --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice`) and trained 100 online steps (`1,600` rollouts) with `0.000-nats` NCCL weight sync and live White Circle `POST /api/events` verification. As a combined intervention vs GRPO v1 (`lr` `1.5e-5 -> 6.0e-6`, `beta` `0.02 -> 0.04`, `token_budget` `130 -> 190`, `extra_call_penalty` `0.04 -> 0.02`, `multihop_call_budget=3`, `exempt_offset_calls=true`), GRPO v2 prevented GRPO v1's step 50–100 collapse and added incremental RL gains over SFT on validation, multi-hop synthesis, deep offset scrolling, and test-time budget scaling; individual knobs were not isolated separately.
5. **Final merge:** Selected `checkpoint-50` on validation and merged onto Stage-1 merged weights (`okkkk3/halo-frugal-ministral3-8b-grpo-v2`).

## Result

Three evaluation tiers are reported separately: **91-Q validation** (used for checkpoint selection), **80-Q reused reserved test** (evaluated across Qwen GRPO v5, Ministral GRPO v1, and Ministral GRPO v2 for cross-model comparison, not a single-shot untouched split), and **113-Q public open-licensed holdout** (`httpx`, `Click`, `pytest`, `Caddy`, zero Kimi authorship).

- **Public 113-Row Open Holdout (3 paired seeds `0, 1, 2`, 1× H100 cold-start from HF Hub in 19.5–22.9 min, [ministral3-v2-public-holdout-3seed-reproduce.json](../project/artifacts/eval/ministral3-v2-public-holdout-3seed-reproduce.json)):**
  - **Selection-3 Mean:** `0.002415` (Base) to **`0.467040`** (**`+46.46 pts`**; SFT drove most of the jump, GRPO v2 added incremental precision and multi-hop scaling).
  - **All-5 Mean:** `0.035024` to **`0.391674`** (**`+35.67 pts`**); **Exact:** `0.0%` to **`11.43%`** (`+11.43 pts`); **Multi-Hop:** `0.72%` to **`32.85%`** (`+32.13 pts`); **Abstention:** `0.0%` to **`95.83%`** (`+95.83 pts`); **Citations:** `13.56%` to **`42.82%`** (`+29.26 pts`); **Troubleshooting:** `3.23%` to **`12.90%`** (`+9.67 pts`).
  - **Efficiency & Test-Time Scaling:** Tokens fell `25,781` to **`22,186`** (−13.9%), tool calls fell `363.0` to **`310.0`** (−14.6%), turn-limit failures fell `36.7` to **`5.0`** (−31.7 failures), wall time fell `654.0s` to **`460.0s`** (−29.7%), and tokens/supported fell `1,462.9` to **`482.3`** (−67.0%). At `max_rounds=6` ([ministral3-budget-pareto.json](../project/artifacts/eval/ministral3-budget-pareto.json)), GRPO v2 reaches **`47.11%` Sel3**.
- **Reused 80-Question Reserved Test Split (3 paired seeds `0, 1, 2`, zero variance, [ministral3-v2-locked-test-results.json](../project/artifacts/eval/ministral3-v2-locked-test-results.json)):**
  - **Selection-3 Mean:** `0.041667` to **`0.609127`** (**`+56.74 pts`**); **All-5 Mean:** `0.104537` to **`0.597189`** (**`+49.27 pts`**).
  - **Exact:** `0.0%` to **`28.57%`**; **Multi-Hop:** `12.50%` to **`54.17%`**; **Abstention:** `0.0%` to **`100.0%`** (`0.0` false abstentions); **Citations:** `12.27%` to **`60.86%`**; **Troubleshooting:** `27.50%` to **`55.00%`**.
  - **Efficiency:** Turn-limit failures dropped `22.7` to **`0.0`**, malformed calls stayed **`0.0`**, deep `offset` scrolls rose `9.0` to **`21.0`**, tool calls dropped `267.0` to **`207.0`**, wall time dropped `421.7s` to **`332.2s`**, and tokens/supported dropped `1,330.4` to **`263.2`** (−80.2%).
- **Validation & Independent Audits (91 Qs):** Validation Sel3 rose `10.29%` to **`58.85%`** (`+48.56 pts`). Live White Circle flags dropped `8/91` to **`2/91`** (`4/91` to **`0/91`** local). Independent non-Mistral Kimi blind judge (91/91 Qs, `0` errors) rated factual accuracy `65.4%` to **`81.3%`** (`+15.9 pts`) and groundedness `61.5%` to **`82.4%`** (`+20.9 pts`). Tool-free format bleed was **`0/120`**.

## How to reproduce

**Public evaluation (1× H100 inside unmodified Halo 1.3.0 Docker image, 19.5–22.9 min cold-start paired Base + GRPO v2; outputs written outside the repo to `/tmp/halo-frugal-public-eval/`):**

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

**Full 7-stage training pipeline from a clean checkout (2× H200/H100 inside Halo 1.3.0 image; supports `--dry-run` offline and `--no-white-circle` without an API key):**

```bash
python project/scripts/reproduce_training.py --track ft-mistral --work-dir /tmp/halo-frugal-train-mistral
```

*(Original cloud execution used `run_modal_evidence_sft.py --run-id ministral3-sft-v1 --receipt /tmp/ministral3-sft-v1-receipt.json --base-model-id mistralai/Ministral-3-8B-Instruct-2512-BF16 --base-revision fb3313d27dd71163eb24636a1845883489b542f2 --conversations <path>/train/ministral3_sft_v1.jsonl --recipe project/configs/sft-ministral3-8b-evidence-v1.yaml`, followed by `merge_adapter_modal.py`, then HF Jobs 2× H200 vLLM + `train_grpo.py project/configs/grpo-ministral3-8b-v2.yaml`.)*

## What it builds on

Nothing from other competition participants (`builds_on: []`). Built on White Circle Halo 1.3.0, `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0), and 22 open-licensed documentation roots.

## Limits

- Tool-free `openai/gsm8k` test accuracy fell **`5.0 pts`** (`84.0%` to `79.0%`) as direct chat replies shortened, with `0/120` format bleed.
- Live White Circle validation flags fell from `8/91` to `2/91` (`0/91` local flags), leaving 2 residual live flags.
- On the 113-Q open holdout, mean turn-limit hits fell from `36.7` to `5.0` (vs `0.0` on the 80-Q reused reserved test).
- The 80-Q reserved test split was evaluated across multiple final candidate runs rather than a single untouched pass; GRPO v2 changed six RL hyperparameters together without single-factor ablations.
- Archived `ministral3-budget-pareto.json` shows `0`/`null` for `supported_answers`, `turn_limit_hits`, and `tokens_per_supported` due to an earlier key-lookup bug fixed in `run_modal_pareto_eval.py` (original artifact preserved untouched).
- Pixtral vision tower stayed frozen (`0.00%` trainable); multimodal image tasks were not evaluated.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
