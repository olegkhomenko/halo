# Research: Expand the training sites

Decisions come from the scripts and the 2026-12-04 dev check. No item is left open.

## Named sites use the pilot writer

**Decision**: Call `generate_site` with the pilot quotas (7, 6, 5, 2) and prompt version `slice-1`. Write `project/artifacts/slice/<site>.jsonl`. Do not call `generate_published`.

**Rationale**: `generate_published` refuses until the model gate locks a Hub id, and it would walk the whole matrix. `generate_site` already verifies quotations and fills a quota. A new prompt version keeps the pilot cache from being reused on different pages.

**Alternatives considered**: Locking the Hub id so the published generator can run. That opens the full matrix, which this slice is avoiding.

## Forty pages is a flag, not a new collector

**Decision**: `crawl_matrix.py --sites <ids> --page-limit 40` passes that cap into `collect_matrix`. Without the flag, each slot keeps the limit in `sites.json`.

**Rationale**: `--sites` already selects slots. Today a non-pilot crawl uses the slot limit of 110. The spec caps this slice at 40.

**Alternatives considered**: Editing `page_limit` in `sites.json`. That would change the later full matrix, not only this slice.

## SGLang is scored beside training, not inside it

**Decision**: SGLang questions land in `project/artifacts/slice/sglang.jsonl` and are the only score set. Training rows are Stripe, DuckDB, Modal, FastAPI, uv, and Firecrawl. Scoring uses the same `score_split` path as the dev check, seed 0, base checkpoint and the new adapter.

**Rationale**: `eval_model.py` refuses a row whose split is not `test`. SGLang's matrix split is `val`. Stuffing it into the published test file would mix this check with the five reserved sites.

**Alternatives considered**: Scoring `tgi` and `ray` again. Those questions chose the checkpoint.

## API reference pages stay out of the writer input

**Decision**: For this slice only, drop saved pages whose path has a segment `reference`, `api`, `api-reference`, `_modules`, or `generated` before `generate_site` sees them. The matrix-wide exclude list is unchanged. Firecrawl stores its generated endpoint pages under `api-reference`.

**Rationale**: The vLLM pilot showed that auto-generated API pages produce quotations that are signature fragments. A path filter is enough. A page classifier is not.

**Alternatives considered**: Recrawling with a new cleaner for every site. The other 23 matrix sites are out of this slice.

## Training stays the current LoRA

**Decision**: Rebuild `project/artifacts/dataset/train.jsonl` and `project/artifacts/index/train/` from the six training sites, run `prepare_sft_warmup.py`, then `modal run project/scripts/run_modal_train.py --mode sft --model qwen3-4b`. Same config: 100 steps, batch 1, gradient accumulation 8, max length 4096. The dev-check score inside that script must take the SGLang file instead of the `tgi`/`ray` sample when this slice is scored. The White Circle judge is not called.

**Rationale**: The 2026-12-04 run already fit 40 Stripe and DuckDB traces (final loss 0.08466) and moved citation and token count only. The spec asks for one more train on a wider set, not a new method.

**Alternatives considered**: More steps on the same 40 rows. GRPO. A larger model. All three are outside the spec.
