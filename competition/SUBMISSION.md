# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (pinned revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0)
- Category (optimization tracks): none (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`, `nebius`, `modal`, `lovable`
- Team lead: `@olegkhomenko`
- Branch of the public fork that holds the final code: `work-mistral`

## What changed and why

Out of the box, `Ministral-3-8B-Instruct-2512-BF16` loops into turn-limit crashes on multi-turn technical documentation lookup (`37.3/113` on open holdout, `21.3/80` on reserved test) and never abstains when an answer is missing (`0/24` and `0/8`). **Halo-Frugal (`ft-mistral`)** post-trains `Ministral-3-8B` inside White Circle Halo 1.3.0 in two stages over a local BM25/hybrid docs environment (`search_docs`, `open_page`) with native `[TOOL_CALLS]name[ARGS]{...}` single and parallel tool parsing:

1. **Evidence SFT v1 (`project/configs/sft-ministral3-8b-evidence-v1.yaml`):** Language-model-only regex LoRA (`r=64, alpha=128`, Pixtral vision tower frozen at `0.00%` trainable, `assistant_message_template: "[/INST]"`, `use_liger_kernel: false`, `max_length: 6144`) on `2,109` exact-verified multi-generator (Kimi + Mistral) traces across 18 open-licensed documentation sites (`okkkk3/halo-frugal-open-docs`) with keyword query reformulation, 2-search abstentions, verbatim `Evidence:` quoting, and 100 clean UltraChat tool-free rows (zero raw 2021 GSM8K labels). Merged `checkpoint-130` (~1.0 epoch).
2. **Environmental GRPO v1 (`project/configs/grpo-ministral3-8b-v1.yaml`):** Online RL on 2× H200 with exact `0.000-nats` full-weight NCCL sync into vLLM (`--max-model-len 16384`), live White Circle `POST /api/events` full-trajectory verification, Halo native `_tool_use_shaping()` call/overflow/premature-abstention penalties (`0.31%` invalid frac, `0.94%` truncation, `0.000` malformed calls, `kl=0.00078`), and strict exact-parameter reward alignment. Merged `checkpoint-25`: `okkkk3/halo-frugal-ministral3-8b-grpo-v1`.

## Result

- **Public 113-Row Open Holdout (3 paired seeds `0, 1, 2`, 1× H100 cold-start from HF Hub, [ministral3-public-holdout-3seed-reproduce.json](../project/artifacts/eval/ministral3-public-holdout-3seed-reproduce.json)):**
  - **Selection-3 Mean:** `0.008856` (Base) to **`0.451743`** (**51.01× Base**, identical `0.451743` on all 3 seeds)
  - **All-5 Mean:** `0.041661` to **`0.377195`** (**9.05× Base**); **Exact:** `0.0%` to **`11.43%`**; **Multi-Hop:** `2.66%` to **`28.26%`**; **Abstention:** `0.0%` to **`95.83%`** (23/24 every seed); **Citations:** `14.95%` to **`42.32%`**; **Troubleshooting:** `3.23%` to **`10.75%`**
  - **Efficiency & Reliability:** Turn-limit crashes dropped `37.3` to **`0.0`**, tool calls dropped `364.7` to **`283.0`** (−22.4%), tokens dropped `25,440` to **`22,157`** (−12.9%), wall time dropped `792.2s` to **`571.8s`** (−27.8% faster), and tokens/supported dropped `1,375` to **`478`** (2.87× leaner).
- **Locked 80-Question Reserved Test Split (3 paired seeds `0, 1, 2`, [ministral3-locked-test-results.json](../project/artifacts/eval/ministral3-locked-test-results.json)):**
  - **Selection-3 Mean:** `0.041667` to **`0.565146`** (**13.56× Base**, zero variance across all 3 seeds); **All-5 Mean:** `0.103148` to **`0.575060`** (**5.58× Base**)
  - **Exact:** `0.0%` to **`28.57%`**; **Multi-Hop:** `12.50%` to **`40.97%`**; **Abstention:** `0.0%` to **`100.0%`** (8/8 every seed, **`0.0` false abstentions**); **Citations:** `11.57%` to **`52.99%`**; **Troubleshooting:** `27.50%` to **`65.00%`**
  - **Efficiency & Reliability:** Tool calls dropped `265.3` to **`194.7`** (−26.6%), turn-limit crashes dropped `21.3` to **`0.0`**, malformed calls stayed **`0.0`**, wall time dropped `410.4s` to **`314.7s`** (−23.3% faster), and tokens/supported dropped `1,390` to **`296`** (4.70× leaner). Total tokens moved `14,346.0` to `14,786.7`.
- **Validation & Independent Audits:** Frozen validation (91 Qs) rose `10.29%` to **`59.34%`** Sel3 (`14.64%` to **`59.32%`** All-5). Live White Circle flags dropped `8/91` to **`2/91`** (`4/91` to **`0/91`** local). Independent non-Mistral Kimi blind judge rated factual accuracy `63.6%` to **`81.8%`** and groundedness `61.4%` to **`82.4%`**. Tool-free format bleed was **`0/120`**.

## How to reproduce

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

Runs inside the unmodified public Halo 1.3.0 Docker image on **1× H100** (~20–25 min on H100 SXM; single-model `finetune.eval_command` takes ~10–13 min), downloads public models and open-licensed holdout data with zero tokens and zero installs, and writes reports to `/tmp/halo-frugal-public-eval/`.

## What it builds on

Nothing from other competition participants (`builds_on: []`). Built on White Circle Halo 1.3.0, `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0), and 22 open-licensed documentation roots.

## Limits

- Tool-free `openai/gsm8k` test accuracy moved from `84.0%` to `75.0%` (−9 pts conciseness trade-off as direct chat replies shortened from `935` to `294` chars) with `0/120` format bleed.
- Live White Circle validation flags dropped from `8/91` to `2/91` (`0/91` local flags).
- Strict exact-parameter string equality scores valid paraphrases as 0; independent Kimi blind judge rates factual accuracy at `81.8%` (`82.4%` grounded).
- Language-model-only regex LoRA froze the Pixtral vision tower (`0.00%` trainable); image/multimodal tool tasks were not evaluated.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
