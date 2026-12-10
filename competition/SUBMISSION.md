# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (pinned revision `cdbee75f17c01a7cc42f958dc650907174af0554`)
- Category (optimization tracks): none (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`, `nebius`, `modal`, `lovable`
- Team lead: `@olegkhomenko`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Small instruct models fail technical documentation lookup in two opposite ways: they hallucinate answers without opening pages, or they waste turns scrolling without verifying quotes. **Halo-Frugal** post-trains `Qwen/Qwen3-4B-Instruct-2507` inside White Circle Halo 1.3.0 in two stages over a local BM25/hybrid documentation environment (`search_docs`, `open_page`):

1. **Evidence SFT v4 (`project/configs/sft-qwen3-4b-evidence-v4.yaml`):** Trains LoRA (`r=64, alpha=128`) on 1,594 verified multi-turn traces across 18 open-licensed documentation corpora (`okkkk3/halo-frugal-open-docs`), teaching verbatim `Evidence:` quoting for multi-hop and troubleshooting answers, concise strict replies for exact-parameter queries, distractor page-pivot recovery, and clean abstention.
2. **Environmental GRPO v5 (`project/configs/grpo-qwen3-4b-v5.yaml`):** Trains online against vLLM on 2× H200 with live White Circle `POST /api/events` full-trajectory verification, Halo native `_tool_use_shaping()` call/overflow penalties (cutting invalid episodes to 0.75%), and strict exact-parameter reward alignment (cutting `Evidence:` leakage from 32/35 to 3/35). Merged checkpoint: `okkkk3/halo-frugal-qwen3-4b-grpo-v5`.

## Result

- **Public 113-row Zero-Kimi Mistral Open Holdout (3 paired seeds `0, 1, 2`, 1× H100 from HF Hub, [public-holdout-3seed-reproduce.json](../project/artifacts/eval/public-holdout-3seed-reproduce.json)):**
  - **Selection-3 Mean:** `0.016908` (Base) to **`0.386738`** (**22.87× Base**)
  - **All-5 Mean:** `0.021091` to **`0.353065`** (**16.74× Base**)
  - **Abstention:** `0.0%` to **`91.7%`**; **Citation Precision:** `2.25%` to **`44.38%`**; **Malformed Calls:** `2.0` to **`0.0`**
  - **Efficiency:** Generated tokens dropped `22,363` to **`17,594`** (−21.3%), wall time dropped `528.5s` to **`369.2s`** (−30.1%), and tokens per supported answer dropped `11,182` to **`391`** (28.6× leaner). Tool calls rose `208.0` to `310.7` and turn-limit hits rose `0.0` to `11.7`.
- **Locked 80-Question Reserved Test Split (3 paired seeds `0, 1, 2`, [locked-test-grpo-v5-results.json](../project/artifacts/eval/locked-test-grpo-v5-results.json)):**
  - **Selection-3 Mean:** `0.060185` to **`0.543651`** (**9.03× Base**); **All-5 Mean:** `0.113704` to **`0.534597`** (4.70× Base)
  - **Exact:** `0.0%` to `21.43%`; **Multi-Hop:** `18.06%` to `41.67%`; **Abstention:** `0.0%` to **`100.0%`** (8/8 every seed); **Citations:** `12.96%` to `55.03%`; **Troubleshooting:** `25.83%` to `49.17%`
  - **Efficiency:** Fewer tokens (`12,918.3` to **`12,601.3`**), faster wall time (`433.3s` to **`423.6s`**), `0.0` malformed calls (vs `3.7`), `0.0` turn-limit hits, and `261` vs `1,387` tokens/supported (5.31× leaner). Tool calls rose `149.7` to `210.0`.
- **Independent Audits:** Live White Circle full-trajectory flags dropped `14/91` to **`0/91`** (`23/91` to `0/91` local); Mistral blind semantic judge rated factual accuracy `65.0%` to **`84.4%`** and groundedness `67.2%` to **`87.2%`** (Kimi blind judge: `50.0%` to `74.4%`); tool-free format bleed was **`0/120`**.

## How to reproduce

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

Runs inside the unmodified public Halo 1.3.0 Docker image on **1× H100** in **15 minutes** (single-model `finetune.eval_command` takes **6.2 minutes**), downloads public models and open-licensed holdout data with zero tokens and zero installs, and writes reports to `/tmp/halo-frugal-public-eval/`.

## What it builds on

Nothing from other competition participants (`builds_on: []`). Built on White Circle Halo 1.3.0, `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), and 22 open-licensed documentation roots.

## Limits

- Tool-free `openai/gsm8k` test accuracy moved from `94.0%` to `86.0%` (−8 pts conciseness trade-off) with `0/120` format bleed.
- On the harder Mistral holdout, GRPO v5 reached `91.7%` abstention recall with `14/89` false abstentions and `11.7` mean turn-limit hits (vs `0/80` on reserved test).
- Strict exact-parameter string equality scores valid paraphrases as 0; blind semantic judges measure `74.4%–84.4%` factual accuracy.
- Tuned specifically for `Qwen/Qwen3-4B-Instruct-2507` on H100/H200 GPUs.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
