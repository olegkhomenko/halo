# Quickstart: Expand the training sites

Prerequisites: `FIRECRAWL_API_KEY` and `NEBIUS_API_KEY` in the repo-root `.env`. `WRITER_MODEL` is `moonshotai/Kimi-K3.1-Pro`. Modal is logged in. Stripe and DuckDB pilot files are already under `project/artifacts/pilot/`.

## 1. Collect

```bash
python project/scripts/crawl_matrix.py --sites modal,fastapi,uv,firecrawl,sglang --page-limit 40
```

Expected: the command prints a credit total and those five site ids. A second run does not pay for saved URLs.

## 2. Write questions

```bash
python project/scripts/generate_dataset.py --sites modal,fastapi,uv,firecrawl,sglang --seed 0
```

Expected: each of the five files under `project/artifacts/slice/` has 20 lines. The mix in each file is 7, 6, 5, 2. If a site falls short, `shortfall.json` names it and the command exits non-zero. Stop there. Do not train.

## 3. Train

Concatenate Stripe, DuckDB, Modal, FastAPI, uv, and Firecrawl into `project/artifacts/dataset/train.jsonl`. Leave vLLM and SGLang out. Build `project/artifacts/index/train/` from those six sites only.

```bash
python project/scripts/prepare_sft_warmup.py
modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b
```

Expected: 100 optimizer steps finish, then two reports appear under `project/artifacts/eval/slice/`.

## 4. Read the score

On SGLang, the trained assistant is higher than the base on exact parameter, multi-hop, and abstention. Citation is not lower. The report still lists tokens, tool calls, and any score that fell. `tgi`, `ray`, Adyen, Pydantic, Qdrant, PostHog, and Convex are unchanged.
