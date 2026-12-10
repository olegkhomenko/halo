"""Upload Halo-Frugal merged model weights and 100% open-licensed datasets to HuggingFace Hub.

Creates/updates two repos (private by default until flipped public before final submission):
  - Model:   okkkk3/halo-frugal-qwen3-4b-grpo-v5  (uploaded cloud-to-cloud from Modal volume)
  - Dataset: okkkk3/halo-frugal-open-docs         (uploaded locally, 100% open-licensed sites only)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.envfile import load_dotenv  # noqa: E402
from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - halo
  - white-circle-halo-competition
  - grpo
  - tool-use
  - documentation-qa
  - qwen3
datasets:
  - okkkk3/halo-frugal-open-docs
language:
  - en
---

# Halo-Frugal: Qwen3-4B-Instruct-2507 (GRPO v5)

**Built for the White Circle Halo Competition (`ft-hf` post-training track).**

`halo-frugal-qwen3-4b-grpo-v5` is a two-stage post-trained `Qwen/Qwen3-4B-Instruct-2507` checkpoint (pinned revision `cdbee75f17c01a7cc42f958dc650907174af0554`) trained inside **White Circle Halo 1.3.0** to perform frugal, evidence-grounded multi-turn documentation research over local `search_docs` and `open_page` tools.

## Training Recipe

1. **Stage 1 — Evidence SFT v4 (Modal H100, 17m 19s):** LoRA (`r=64, alpha=128`) trained on 1,594 verified multi-turn traces across 18 open-licensed documentation sites (1,065 pages), teaching verbatim `Evidence:` quoting for multi-hop/troubleshooting, concise strict answers for `exact_parameter`, distractor page-pivot recovery, and clean abstention. `checkpoint-200` merged onto base.
2. **Stage 2 — Environmental GRPO v5 (HF Jobs 2× H200, 100 steps):** LoRA (`r=32, alpha=64`, `lr=1.5e-5`, `beta=0.02`, `token_budget=130`, `extra_call_penalty=0.04`, `turn_overflow_penalty=0.25`, `exact_facts=true`) trained online against vLLM with **live White Circle `POST /api/events` full-trajectory verification** enabled on every rollout (0.000 flagged rate, 0.75% invalid rate, `kl=0.00331`). `checkpoint-75` merged onto Stage 1.

## Measured Results

### Locked 3-Seed Reserved Test Split (80 unseen Qs: Adyen, Convex, PostHog, Qdrant)

| Metric (3-Seed Mean) | Base (`Qwen3-4B-Instruct-2507`) | `halo-frugal-qwen3-4b-grpo-v5` | Gain |
|---|---:|---:|---:|
| **Selection-3 Mean** (Exact / Multi-Hop / Abstention) | 6.02% | **54.37%** | **9.03×** |
| **All-5 Mean** | 11.37% | **53.46%** | **4.70×** |
| Exact Parameter (strict match, 28 Qs) | 0.00% | **21.43%** | +21.4 pts |
| Multi-Hop (24 Qs) | 18.06% | **41.67%** | 2.31× |
| Abstention (8 Qs) | 0.00% | **100.0%** | 8/8 all seeds |
| Citation Precision | 12.96% | **55.03%** | 4.25× |
| Troubleshooting (20 Qs) | 25.83% | **49.17%** | 1.90× |
| Total Generated Tokens / Wall Time | 12,918 / 433.3s | **12,601 / 423.6s** | Leaner & faster |
| Tokens per Supported Answer | 1,387 | **261** | **5.31× leaner** |
| Malformed Calls / Turn-Limit Hits | 3.7 / 0.0 | **0.0 / 0.0** | Zero faults |

### Public 113-Row Zero-Kimi Mistral Open-Licensed Holdout (`httpx`, `Click`, `pytest`, `Caddy`)

| Model | Sel3 Mean | All-5 Mean | Abstention | Tokens | Tok / Supported |
|---|---:|---:|---:|---:|---:|
| Base | 1.69% | 2.00% | 0.0% (0/24) | 22,328 | 11,164 |
| SFT v4 (no RL) | 34.71% | 32.39% | 79.2% (19/24) | 17,607 | 400 |
| **`halo-frugal-qwen3-4b-grpo-v5`** | **37.55% (22.2×)** | **34.71% (17.4×)** | **91.7% (22/24)** | **17,611 (−21.1%)** | **391 (28.6×)** |

### Independent Safety, Semantic & Non-Regression Audits
- **Live White Circle Full-Trajectory Audit (91 val Qs, 0 API errors):** Cut live policy flags from **14/91** (Base) to **0/91** (local flags **23/91 → 0/91**).
- **Dual Blind Semantic Judges (val):** `mistral-large-2512` rated factual accuracy **84.4%** / groundedness **87.2%** (Base: `65.0%` / `67.2%`); `moonshotai/Kimi-K3.1-Pro` rated **74.4%** / **75.6%** (Base: `50.0%` / `50.6%`).
- **General Chat & Math Check (100 `openai/gsm8k` test + 20 tool-free chat prompts):** **0 / 120 format bleed**; GSM8K moved `94.0% → 86.0%` (−8 pts conciseness trade-off as chat length dropped 40% from 655 to 394 chars).

## Known Limitations
- Tool-free GSM8K math accuracy carries a −8 pt conciseness trade-off (`94% → 86%`) with zero tool/citation format bleed.
- On harder out-of-distribution docs (`fresh_holdout`), abstention recall is 91.7% with 14/89 false abstentions.
- Tuned specifically for `Qwen/Qwen3-4B-Instruct-2507` on H100/H200 GPUs.

## Team & License
- **Team lead:** `@olegkhomenko`
- **License:** Apache-2.0 (matching `Qwen/Qwen3-4B-Instruct-2507`).
"""

DATASET_CARD = """---
license: mit
tags:
  - halo
  - white-circle-halo-competition
  - tool-use
  - documentation-qa
  - multi-hop
  - abstention
language:
  - en
---

# Halo-Frugal Open-Licensed Documentation Benchmark & Training Corpus

**Built for the White Circle Halo Competition (`ft-hf` post-training track).**

This repository contains 100% open-licensed documentation Q&A datasets, verified multi-turn Evidence SFT traces, and a zero-overlap public evaluation holdout with its pre-built BM25 + hybrid search index. Zero proprietary SaaS documentation is redistributed here.

## Contents

- `train/train_scaled.jsonl` — **1,922** verified Q&A rows across 18 open-licensed documentation sites, authored with `moonshotai/Kimi-K3.1-Pro` on Nebius Token Factory (`exact_parameter`, `multi_hop`, `troubleshooting`, `abstention`).
- `train/mistral_train_rows.jsonl` — **216** additional verified open-licensed Q&A rows across the same 18 sites authored with `mistral-large-2512` (used in multi-generator v6 ablations).
- `train/evidence_sft_v4.jsonl` — **1,594** verified multi-turn tool-use SFT traces (`<= 4,096` Qwen3 tokens) with verbatim `Evidence:` excerpts and distractor page-pivot recovery, used to train Stage 1 of `okkkk3/halo-frugal-qwen3-4b-grpo-v5`.
- `eval/fresh_holdout/val.jsonl` — **113** zero-overlap out-of-distribution evaluation questions (`35` exact parameter, `31` troubleshooting, `24` abstention, `23` multi-hop) authored independently by **`mistral-large-2512`** (zero Kimi authorship) over 129 freshly crawled pages from 4 unseen open-licensed sites.
- `eval/fresh_holdout/index/val/{documents,bm25,hybrid}.json` + `eval/fresh_holdout/manifest.json` — Frozen local search index and SHA-256 manifest for reproducible zero-network evaluation.

## Open-Source Source Licenses (22 Sites Total)

### Training Corpus (18 Sites)
- **MIT:** DuckDB, FastAPI, Typer
- **Apache-2.0 / MIT:** uv
- **Apache-2.0:** vLLM, Neon Docs, Supabase Docs, HuggingFace Transformers, TRL, ClickHouse Docs, LanceDB, PyArrow, Docker Docs, OpenTelemetry, Prometheus
- **BSD-3-Clause:** Django
- **CC-BY-4.0:** Cloudflare Workers Docs
- **PostgreSQL License:** PostgreSQL Docs

### Fresh Holdout Evaluation Split (4 Unseen Sites, Zero Overlap)
- **BSD-3-Clause:** httpx, Click
- **MIT:** pytest
- **Apache-2.0:** Caddy

## Integrity & Anti-Contamination Guarantees
- Zero site, URL, or question overlap between `train/` and `eval/fresh_holdout/` (and zero overlap with the competition's private validation and locked test splits).
- Every `gold_quote` in answerable rows is verified verbatim inside the indexed source markdown page.
- Crawled with Firecrawl (`2,026` total credits across all 22 sites).

## Team
- **Team lead:** `@olegkhomenko`
"""


def _upload_model_remote(merged_rel: str, repo_id: str, private: bool, card_text: str) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    src = CACHE / merged_rel
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"missing merged model at {src}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    # Write README.md to a temp copy or upload directly
    readme_tmp = Path("/tmp/MODEL_README.md")
    readme_tmp.write_text(card_text, encoding="utf-8")
    commit_weights = api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload merged halo-frugal-qwen3-4b-grpo-v5 bfloat16 weights",
    )
    commit_card = api.upload_file(
        path_or_fileobj=str(readme_tmp),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add White Circle Halo Competition model card",
    )
    return {
        "repo_id": repo_id,
        "private": private,
        "weights_commit": str(getattr(commit_weights, "oid", "")),
        "card_commit": str(getattr(commit_card, "oid", "")),
    }


def upload_dataset(repo_id: str, private: bool, sft_v4_path: Path) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "train").mkdir(parents=True)
        (stage / "eval" / "fresh_holdout" / "index" / "val").mkdir(parents=True)
        (stage / "README.md").write_text(DATASET_CARD, encoding="utf-8")

        shutil.copy2(ROOT / "project/artifacts/scaled/train_scaled.jsonl", stage / "train/train_scaled.jsonl")
        shutil.copy2(ROOT / "project/artifacts/scaled/mistral_train_rows.jsonl", stage / "train/mistral_train_rows.jsonl")
        shutil.copy2(sft_v4_path, stage / "train/evidence_sft_v4.jsonl")

        fh = ROOT / "project/artifacts/fresh_holdout"
        shutil.copy2(fh / "val.jsonl", stage / "eval/fresh_holdout/val.jsonl")
        shutil.copy2(fh / "manifest.json", stage / "eval/fresh_holdout/manifest.json")
        for name in ("documents.json", "bm25.json", "hybrid.json"):
            shutil.copy2(fh / "index/val" / name, stage / "eval/fresh_holdout/index/val" / name)

        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Upload 100% open-licensed Halo-Frugal train and fresh holdout datasets",
        )
    return {"repo_id": repo_id, "private": private, "commit": str(getattr(commit, "oid", ""))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo", default="okkkk3/halo-frugal-qwen3-4b-grpo-v5")
    parser.add_argument("--dataset-repo", default="okkkk3/halo-frugal-open-docs")
    parser.add_argument("--merged-rel", default="halo-frugal/merged/grpo-v5-step75-merged")
    parser.add_argument("--sft-v4", type=Path, default=Path("/tmp/evidence-sft-v4-verified.jsonl"))
    parser.add_argument("--public", action="store_true", help="create as public (default: private)")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--skip-dataset", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    private = not args.public

    if not args.skip_dataset:
        print(f"[publish] Uploading dataset -> {args.dataset_repo} (private={private})...", flush=True)
        ds_res = upload_dataset(args.dataset_repo, private, args.sft_v4)
        print("[publish] Dataset DONE:", ds_res, flush=True)

    if not args.skip_model:
        import modal  # noqa: PLC0415

        print(f"[publish] Uploading model from Modal -> {args.model_repo} (private={private})...", flush=True)
        image = modal.Image.from_registry(trainer_image("H100")).entrypoint([])
        app = modal.App("halo-frugal-publish-hf")
        volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
        fn = app.function(
            image=image,
            cpu=4,
            volumes={str(CACHE): volume},
            secrets=[modal.Secret.from_name("huggingface-secret")],
            timeout=1800,
            serialized=True,
            include_source=False,
        )(_upload_model_remote)
        with app.run():
            m_res = fn.remote(args.merged_rel, args.model_repo, private, MODEL_CARD)
        print("[publish] Model DONE:", m_res, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
