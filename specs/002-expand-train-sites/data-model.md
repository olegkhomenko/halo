# Data model: Expand the training sites

Records keep the fields already checked by `verify_record`. This slice adds files, not fields.

## Saved site

Pages already stored under `project/raw_crawl/<domain>/<site>/`. This slice collects only `modal`, `fastapi`, `uv`, `firecrawl`, and `sglang`, at most 40 kept pages each. A page whose path segment is `reference`, `api`, `api-reference`, `_modules`, or `generated` is kept on disk if the crawler saved it, and is omitted from the writer input.

## Training question

One JSON object per line. The type mix for each new site is 7 `exact_parameter`, 6 `multi_hop`, 5 `troubleshooting`, 2 `abstention`. An answerable quotation is an exact span of at least 40 characters. A refusal has empty quotations and the asked fact is absent from the saved pages.

Files:

| File | Sites | Role |
|---|---|---|
| `project/artifacts/pilot/stripe.jsonl` | stripe | Training. Already written. |
| `project/artifacts/pilot/duckdb.jsonl` | duckdb | Training. Already written. |
| `project/artifacts/slice/modal.jsonl` | modal | Training. |
| `project/artifacts/slice/fastapi.jsonl` | fastapi | Training. |
| `project/artifacts/slice/uv.jsonl` | uv | Training. |
| `project/artifacts/slice/firecrawl.jsonl` | firecrawl | Training. |
| `project/artifacts/dataset/train.jsonl` | the six rows above, concatenated | Input to `prepare_sft_warmup.py`. |

`project/artifacts/pilot/vllm.jsonl` is not concatenated. A shortfall file `project/artifacts/slice/shortfall.json` is written when a site has fewer than 20 accepted questions, and training does not start.

## Check set

`project/artifacts/slice/sglang.jsonl`. Same record shape. Removed when a question is a near duplicate of a training question or of a `tgi` or `ray` question. Not copied into `project/artifacts/dataset/test.jsonl`.

## Score report

Two JSON reports from one seed, written under `project/artifacts/eval/slice/`. Each report has the fields `score_dataset` already writes: `exact_parameter`, `multi_hop`, `citation_precision`, `abstention_accuracy`, `tool_calls`, `total_tokens`, `malformed_calls`, `parsed_calls`, `total_calls`. Both assistants are present, including a score that fell.

## As run

The file table above is the plan. The closed slice left these files instead:

| File | Role |
|---|---|
| `project/artifacts/dataset/train.jsonl` | 160 training rows: stripe, duckdb, fastapi, uv, cloudflare-workers, adapty, amplitude, neon. |
| `project/artifacts/slice/shortfall.json` | `modal`, `firecrawl`, and `sglang` still short. |
| `project/artifacts/eval/slice/sglang.jsonl` | 11 SGLang rows. No `project/artifacts/slice/sglang.jsonl`. |
| `project/artifacts/index/train/` | Index of the eight training sites. |
