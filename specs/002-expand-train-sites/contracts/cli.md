# CLI contract

Scripts stay under `project/scripts/` and run with `python`. They exit 0 on success and non-zero on a missing key, a credit refusal, or a shortfall. This slice does not add a script.

## crawl_matrix.py

```bash
python project/scripts/crawl_matrix.py --sites modal,fastapi,uv,firecrawl,sglang --page-limit 40
```

`--page-limit` overrides the slot limit for that invocation. Saved URLs are not fetched again. Sites absent from this list are not collected.

## generate_dataset.py

```bash
python project/scripts/generate_dataset.py --sites modal,fastapi,uv,firecrawl,sglang --seed 0
```

Calls `generate_site` with the pilot quotas and prompt version `slice-1`. Writes `project/artifacts/slice/<site>.jsonl`. Writes `project/artifacts/slice/shortfall.json` and exits non-zero when any named site has fewer than 20 accepted questions. Does not write `project/artifacts/dataset/train.jsonl` and does not require a locked Hub id.

`--pilot` and `--splits` keep their current behavior.

## Train and score

Training input is built by concatenating the six training JSONL files and building the index from those sites' pages, then:

```bash
python project/scripts/prepare_sft_warmup.py
modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b
```

The SFT mode scores `project/artifacts/slice/sglang.jsonl` for this slice, seed 0, and writes both reports under `project/artifacts/eval/slice/`. The GPU is the script default, one H100.
