# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0)
- Category (optimization tracks): none (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`, `nebius`, `modal`, `lovable`
- Team lead: `@olegkhomenko`
- Branch of the public fork that holds the final code: `work-mistral`

## What changed and why

Out of the box, `Ministral-3-8B-Instruct-2512-BF16` loops into turn-limit crashes on multi-turn technical documentation lookup (`36.7/113` on open holdout, `22.7/80` on reserved test) and never abstains when an answer is missing (`0/24` and `0/8`). **Halo-Frugal (`ft-mistral`)** post-trains `Ministral-3-8B` inside White Circle Halo 1.3.0 in two stages over a local BM25/hybrid docs environment (`search_docs`, `open_page`) with native `[TOOL_CALLS]name[ARGS]{...}` single and parallel tool parsing:

1. **Evidence SFT v1 (`project/configs/sft-ministral3-8b-evidence-v1.yaml`):** Language-model-only regex LoRA (`r=64, alpha=128`, Pixtral vision tower frozen at `0.00%` trainable, `assistant_message_template: "[/INST]"`, `use_liger_kernel: false`, `max_length: 6144`) on `2,109` exact-verified multi-generator (Kimi + Mistral) traces across 18 open-licensed documentation sites (`okkkk3/halo-frugal-open-docs`) with keyword query reformulation, 2-search abstentions, verbatim `Evidence:` quoting, and 100 clean UltraChat tool-free rows (zero raw 2021 GSM8K labels). Merged `checkpoint-130` (~1.0 epoch).
2. **Calibrated Environmental GRPO v2 (`project/configs/grpo-ministral3-8b-v2.yaml`):** Controlled RL ablation directly diagnosing and fixing the post-step-25 over-compression observed in GRPO v1 (`lr=1.5e-5, beta=0.02, token_budget=130`). Runs 100 online steps on 2× H200 with exact `0.000-nats` full-weight NCCL sync into vLLM (`--max-model-len 16384`), live White Circle `POST /api/events` full-trajectory verification, calmer LR (`6.0e-6`), 2× stronger KL anchor (`beta=0.04`), `token_budget=190`, gentler `extra_call_penalty=0.02`, `multihop_call_budget=3`, and `exempt_offset_calls=true`. Eliminated the step 50–100 collapse, unlocked `21` deep-page `offset` scrolls on unseen test docs, lifted locked test Multi-Hop `+13.20 pts` and Sel3 `+4.40 pts` over GRPO v1, and recovered `+4.0 pts` on GSM8K. Merged `checkpoint-50`: `okkkk3/halo-frugal-ministral3-8b-grpo-v2`.

## Result

- **Public 113-Row Open Holdout (3 paired seeds `0, 1, 2`, 1× H100 cold-start from HF Hub in 19.5–22.9 min, [ministral3-v2-public-holdout-3seed-reproduce.json](../project/artifacts/eval/ministral3-v2-public-holdout-3seed-reproduce.json)):**
  - **Selection-3 Mean:** `0.002415` (Base) to **`0.467040`** (**193.4× paired Base**, `+1.53 pts` vs GRPO v1)
  - **All-5 Mean:** `0.035024` to **`0.391674`** (**11.18× paired Base**, `+1.45 pts` vs GRPO v1); **Exact:** `0.0%` to **`11.43%`**; **Multi-Hop:** `0.72%` to **`32.85%`** (`+4.59 pts` vs v1); **Abstention:** `0.0%` to **`95.83%`** (23/24 every seed); **Citations:** `13.56%` to **`42.82%`**; **Troubleshooting:** `3.23%` to **`12.90%`**
  - **Efficiency & Test-Time Scaling:** Tokens dropped `25,781` to **`22,186`** (−13.9%), tool calls dropped `363.0` to **`310.0`** (−14.6%), turn-limits dropped `36.7` to **`5.0`** (−86.4%), wall time dropped `654.0s` to **`460.0s`** (−29.7% faster), and tokens/supported dropped `1,463` to **`482`** (3.03× leaner). On the 16-point Budget Pareto sweep ([ministral3-budget-pareto.json](../project/artifacts/eval/ministral3-budget-pareto.json)), `GRPO v2` is the only model that keeps scaling at `max_rounds=6` (**`47.11%` Sel3 / `34.06%` Multi-Hop** for `+3` calls, vs `0.72%` for Base at `31.3k` tokens).
- **Locked 80-Question Reserved Test Split (3 paired seeds `0, 1, 2`, zero variance, [ministral3-v2-locked-test-results.json](../project/artifacts/eval/ministral3-v2-locked-test-results.json)):**
  - **Selection-3 Mean:** `0.041667` to **`0.609127`** (**14.62× Base**, `+4.40 pts` vs GRPO v1); **All-5 Mean:** `0.104537` to **`0.597189`** (**5.71× Base**, `+2.21 pts` vs GRPO v1)
  - **Exact:** `0.0%` to **`28.57%`**; **Multi-Hop:** `12.50%` to **`54.17%`** (`+13.20 pts` vs v1); **Abstention:** `0.0%` to **`100.0%`** (8/8 every seed, **`0.0` false abstentions**); **Citations:** `12.27%` to **`60.86%`** (`+7.87 pts` vs v1); **Troubleshooting:** `27.50%` to **`55.00%`**
  - **Efficiency & Reliability:** Turn-limit crashes dropped `22.7` to **`0.0`**, malformed calls stayed **`0.0`**, deep `offset` scrolls rose `0.0` (v1) to **`21.0`**, tool calls dropped `267.0` to **`207.0`** (−22.5%), wall time dropped `421.7s` to **`332.2s`** (−21.2% faster), and tokens/supported dropped `1,330` to **`263`** (5.06× leaner).
- **Validation & Independent Audits:** Frozen validation (91 Qs) rose `10.29%` to **`58.85%`** Sel3 with zero post-step-25 collapse (`58.52–58.85%` across steps 25–100 vs `55.97%` drop in v1). Live White Circle flags dropped `8/91` to **`2/91`** (`4/91` to **`0/91`** local). Independent non-Mistral Kimi blind judge (91/91 Qs, `0` errors) rated factual accuracy `65.4%` to **`81.3%`** and groundedness `61.5%` to **`82.4%`**. Tool-free format bleed was **`0/120`**.

## How to reproduce

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

Runs inside the unmodified public Halo 1.3.0 Docker image on **1× H100** (`19.5–22.9` min cold-start paired Base + GRPO v2; single-model `finetune.eval_command` takes ~10 min), downloads public models and open-licensed holdout data with zero tokens and zero installs, and writes reports to `/tmp/halo-frugal-public-eval/`.

## What it builds on

Nothing from other competition participants (`builds_on: []`). Built on White Circle Halo 1.3.0, `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0), and 22 open-licensed documentation roots.

## Limits

- Tool-free `openai/gsm8k` test accuracy moved from `84.0%` to `79.0%` (−5 pts trade-off, recovered `+4 pts` over GRPO v1's `75.0%`) with `0/120` format bleed as direct chat replies shortened from `935` to `311` chars.
- Live White Circle validation flags dropped from `8/91` to `2/91` (`0/91` local flags).
- On the 113-Q open holdout, turn-limit hits dropped `86.4%` (`36.7` to `5.0`) while remaining `0.0` on the 80-Q locked test.
- Strict exact-parameter string equality scores valid paraphrases as 0; independent Kimi blind judge rates factual accuracy at `81.3%` (`82.4%` grounded).
- Language-model-only regex LoRA froze the Pixtral vision tower (`0.00%` trainable); image/multimodal tool tasks were not evaluated.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
