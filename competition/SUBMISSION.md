# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (pinned revision `cdbee75f17c01a7cc42f958dc650907174af0554`, Apache-2.0)
- Category (optimization tracks): none (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`, `nebius`, `modal`, `lovable`
- Team lead: `@olegkhomenko`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Small instruct models fail technical documentation lookup in two opposite ways: they answer without opening pages, or they waste turns scrolling without verifying quotes. **Halo-Frugal (`ft-hf`)** post-trains `Qwen/Qwen3-4B-Instruct-2507` inside White Circle Halo 1.3.0 in two stages over a local BM25/hybrid documentation environment (`search_docs`, `open_page`):

1. **Dataset preparation:** Packaged in `okkkk3/halo-frugal-open-docs` with SHA-256 checksums (`checksums.json`): `train/evidence_sft_v4.jsonl` (`1,594` verified conversations across 18 open-licensed sites), `train/train_scaled.jsonl` (`1,922` GRPO prompts), and `train/index/train/` (`1,065` indexed pages).
2. **Stage 1 — Evidence SFT v4 (`project/configs/sft-qwen3-4b-evidence-v4.yaml`, `seed=42`):** LoRA (`r=64, alpha=128`, `assistant_message_template: "<|im_start|>assistant\n"`, `max_length: 4096`) teaching verbatim `Evidence:` quoting for multi-hop/troubleshooting, concise strict replies for exact-parameter queries, distractor page-pivot recovery, and clean abstention. SFT provides the largest jump from Base (`+46.61 pts` on validation, `+33.02 pts` on the public open holdout).
3. **Checkpoint selection & Stage-1 merge:** Selected `checkpoint-200` on the 91-Q validation split and merged into `bfloat16` via Halo's `scripts/after_training/merge_peft_adapters.py --base_revision cdbee75f17c01a7cc42f958dc650907174af0554`.
4. **vLLM rollout server + Stage 2 — Environmental GRPO v5 (`project/configs/grpo-qwen3-4b-v5.yaml`, `seed=42`):** Served Stage-1 merged weights in vLLM (`--tool-call-parser hermes --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice`) and trained 100 online steps (`1,600` rollouts) with live White Circle `POST /api/events` verification, Halo native `_tool_use_shaping()` penalties, and strict exact-parameter reward alignment. GRPO v5 added incremental gains over SFT on validation (`+6.28 pts`), holdout abstention (`+12.50 pts`), and citation precision (`+1.68 pts`).
5. **Final merge:** Selected `checkpoint-75` on validation and merged onto Stage-1 merged weights (`okkkk3/halo-frugal-qwen3-4b-grpo-v5`).

## Result

Three evaluation tiers are reported separately: **91-Q validation** (checkpoint selection), **80-Q reused reserved test** (evaluated across Qwen GRPO v5, Ministral GRPO v1, and Ministral GRPO v2 for cross-model comparison, not a single-shot untouched split), and **113-Q public open-licensed holdout** (`httpx`, `Click`, `pytest`, `Caddy`, zero Kimi authorship).

- **Public 113-row Zero-Kimi Open Holdout (3 paired seeds `0, 1, 2`, 1× H100 from HF Hub, [public-holdout-3seed-reproduce.json](../project/artifacts/eval/public-holdout-3seed-reproduce.json)):**
  - **Selection-3 Mean:** `0.016908` (Base) to **`0.386738`** (**`+36.98 pts`**); **All-5 Mean:** `0.021091` to **`0.353065`** (**`+33.20 pts`**).
  - **Exact:** `0.0%` to `2.86%`; **Multi-Hop:** `5.07%` to `21.50%`; **Abstention:** `0.0%` to **`91.67%`**; **Citation Precision:** `2.25%` to **`44.38%`**; **Troubleshooting:** `3.23%` to `16.13%`; **Malformed Calls:** `2.0` to **`0.0`**.
  - **Efficiency:** Generated tokens dropped `22,363` to **`17,594`** (−21.3%), wall time dropped `528.5s` to **`369.2s`** (−30.1%), and tokens per supported answer dropped `11,182` to **`391`** (−96.5%). Tool calls rose `208.0` to `310.7` and turn-limit hits rose `0.0` to `11.7`.
- **Reused 80-Question Reserved Test Split (3 paired seeds `0, 1, 2`, [locked-test-grpo-v5-results.json](../project/artifacts/eval/locked-test-grpo-v5-results.json)):**
  - **Selection-3 Mean:** `0.060185` to **`0.543651`** (**`+48.35 pts`**); **All-5 Mean:** `0.113704` to **`0.534597`** (**`+42.09 pts`**).
  - **Exact:** `0.0%` to `21.43%`; **Multi-Hop:** `18.06%` to `41.67%`; **Abstention:** `0.0%` to **`100.0%`**; **Citations:** `12.96%` to `55.03%`; **Troubleshooting:** `25.83%` to `49.17%`.
  - **Efficiency:** Tokens `12,918.3` to **`12,601.3`**, wall time `433.3s` to **`423.6s`**, `0.0` malformed calls (vs `3.7`), `0.0` turn-limit hits, and `261` vs `1,387` tokens/supported (−81.2%). Tool calls rose `149.7` to `210.0`.
- **Independent Audits (91 val Qs):** Live White Circle flags dropped `14/91` to **`0/91`** (`23/91` to `0/91` local); Mistral blind semantic judge (90 Qs) rated factual accuracy `65.0%` to **`84.4%`** (`+19.4 pts`) and groundedness `67.2%` to **`87.2%`** (`+20.0 pts`); Kimi blind judge rated factual accuracy `50.0%` to **`74.4%`** (`+24.4 pts`); tool-free format bleed was **`0/120`**.

## How to reproduce

**Public evaluation (1× H100 inside unmodified Halo 1.3.0 Docker image, ~15 min paired Base + GRPO v5; outputs written outside the repo to `/tmp/halo-frugal-public-eval/`):**

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

**Full 7-stage training pipeline from a clean checkout (2× H200/H100 inside Halo 1.3.0 image; supports `--dry-run` offline and `--no-white-circle` without an API key):**

```bash
python project/scripts/reproduce_training.py --track ft-hf --work-dir /tmp/halo-frugal-train-qwen
```

*(Original cloud execution used `run_modal_evidence_sft.py --run-id train-tier2-v4 --receipt /tmp/evidence-sft-v4-receipt.json --conversations <path>/train/evidence_sft_v4.jsonl --recipe project/configs/sft-qwen3-4b-evidence-v4.yaml`, followed by `merge_adapter_modal.py`, then HF Jobs 2× H200 vLLM + `train_grpo.py project/configs/grpo-qwen3-4b-v5.yaml`.)*

## What it builds on

Nothing from other competition participants (`builds_on: []`). Built on White Circle Halo 1.3.0, `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), and 22 open-licensed documentation roots.

## Limits

- Tool-free `openai/gsm8k` test accuracy fell **`8.0 pts`** (`94.0%` to `86.0%`) due to shorter direct chat answers, with `0/120` format bleed.
- On the 113-Q public open holdout, strict `exact_parameter` match is `2.86%`, abstention recall is `91.7%` (`14/89` false abstentions), and mean turn-limit hits are `11.7` (vs `0.0` on the 80-Q reused reserved test).
- The 80-Q reserved test split was evaluated across multiple final candidate runs rather than a single untouched pass.
- Strict exact-parameter string equality penalizes valid paraphrases; blind semantic judges rate factual accuracy at `74.4%–84.4%`.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
