# Data model: Documentation dataset pipeline

Entities for the pipeline in [spec.md](spec.md). Files below `project/raw_crawl/` and `project/artifacts/` are gitignored.

## Site slot

One published documentation source. Backups are substitutes, not extra slots.

| Field | Required | Rules |
|---|---|---|
| `domain` | yes | Stable folder label, one of the seven domains |
| `site` | yes | Stable folder label, unique inside the domain |
| `split` | yes | `train`, `val`, or `test` for matrix slots. Fresh runs use `fresh` and are not matrix slots |
| `root_url` | yes | Absolute `https` URL. Ollama is `https://docs.ollama.com` |
| `backup_url` | no | Absolute URL or null. Tried only when the primary keeps fewer than 30 cleaned pages |
| `page_limit` | yes | Default 110. Hard cap 120. Pilot overrides to 40 |
| `include_prefixes` | no | If set, a path must start with one of them |
| `extra_exclude_segments` | no | Added to the shared exclude list |

Relationships: a slot has one active page set and many question records. A slot may have a stored failed primary plus one backup attempt.

State:

1. `pending` — no manifest entry.
2. `collecting` — map or scrape in progress. Resume continues here.
3. `cleaned` — pages kept, drop counts written.
4. `substituted` — backup replaced the primary. Generation uses the backup.
5. `blocked` — fewer than 30 cleaned pages and no qualifying backup, or the next credit would pass 3,400.

## Saved page

One Firecrawl response after the local cleaner.

| Field | Required | Rules |
|---|---|---|
| `url` | yes | Canonical URL, fragment removed |
| `domain`, `site` | yes | Slot labels |
| `status_code` | yes | From `metadata.statusCode` when Firecrawl returns one |
| `markdown` | when kept | Cleaned markdown. Empty when dropped |
| `kept` | yes | True only for a usable English documentation page |
| `drop_reason` | when dropped | `forbidden`, `missing`, `empty`, `duplicate_url`, `duplicate_text`, `non_english`, `excluded_path` |
| `content_hash` | when kept | SHA-256 of the cleaned markdown |
| `fetched_at` | yes | UTC timestamp |

A kept page belongs to one slot. Duplicate URL or identical cleaned text keeps the first saved copy.

On disk: `project/raw_crawl/<domain>/<site>/pages.json` plus one `pages/<hash>.md` per kept page. A backup attempt uses `project/raw_crawl/<domain>/<site>__backup/`.

## Crawl manifest

One JSON document at `project/raw_crawl/manifest.json`.

| Field | Rules |
|---|---|
| `budget_credits` | 10000 |
| `matrix_cap_credits` | 3400 |
| `spent_credits` | Sum of map, scrape, and live-search holds |
| `sites[]` | One entry per attempt: slot ids, `role` (`primary` or `backup`), `root_url`, `page_limit`, `map_credits`, `scrape_credits`, `pages_kept`, `pages_dropped` by reason, `paths_skipped`, HTTP status counts, `started_at`, `finished_at`, `resume_count`, `active` |
| `pilot` | Present when `--pilot` ran. Lists the three site ids and points at `project/artifacts/pilot/` |
| `writer_freeze` | Hash of writer model, seed, and prompt version. Required before test generation |
| `live_search[]` | Off unless the run turns live search on. Each entry has `query`, `hold` (the matrix live-search credit hold), `reported_cost` (null until the response names one), and `recorded_at`. The hold is added to `spent_credits` and the manifest is saved before `POST /v2/search` |

`spent_credits` is the source for the cap check. A new map or scrape is refused when `spent_credits + cost` would exceed 3,400 during a matrix run.

## Question record

Published as one JSON object per line. Field set matches [contracts/record.schema.json](contracts/record.schema.json).

| Field | Rules |
|---|---|
| `id` | Stable id from the hash of domain, site, normalized question, and question type. Unique in the dataset |
| `domain`, `site` | Slot labels of the active root |
| `split` | `train`, `val`, `test`, or `fresh`. Matrix rows use the slot split |
| `question_type` | `exact_parameter`, `multi_hop`, `troubleshooting`, or `abstention` |
| `question` | Needs a current flag, default, limit, error, or caveat from the saved pages |
| `answer` | Short answer. Abstention says the documentation does not contain the fact |
| `required_facts` | One to three strings on an answerable row. Empty on abstention. Each string appears in at least one quote |
| `gold_urls` | Answerable: distinct `gold_quotes` URLs in first-seen order. Abstention: pages examined, at least one |
| `gold_quotes` | List of `{url, quote}`. Exactly one entry for `exact_parameter` and `troubleshooting`. At least two entries with distinct URLs for `multi_hop`. Empty for `abstention`. Each quote has at least 40 characters and is an exact substring of that URL's cleaned markdown |
| `is_answerable` | True except for `abstention` |

Default quotas per full train site: 63, 54, 45, 18 (total 180). Validation and test sites: 25, 21, 17, 7 (total 70). Pilot site: 7, 6, 5, 2 (total 20). Shares must stay within 5 percentage points of 35 / 30 / 25 / 10.

Files:

- `project/artifacts/dataset/train.jsonl`
- `project/artifacts/dataset/val.jsonl`
- `project/artifacts/dataset/test.jsonl`
- `project/artifacts/dataset/fresh.jsonl` when a fresh run is exported beside the matrix
- `project/artifacts/pilot/<site>.jsonl` for the pilot

Generation order: train and val, write `writer_freeze`, then test. A later change to writer settings does not regenerate test unless the operator passes `--regenerate-all`, which appends a regeneration note to the manifest.

## Inspection report

`project/artifacts/reports/inspect-<seed>.md`. Default seed 0. One hundred training rows, or every training row when fewer exist. Each entry shows the question, the answer, every `gold_quotes` entry, the addresses, the type, the site, `is_answerable`, and the quote-check result.

## Page index

One directory per split under `project/artifacts/index/<split>/`.

| Piece | Role |
|---|---|
| `documents.json` | URL, title, cleaned markdown |
| `bm25.json` | Term statistics for BM25 with k1 = 1.5 and b = 0.75 |
| `hybrid.json` | Identifier 3-gram vectors used by the 0.7 / 0.3 blend |

`search_docs(query, k, mode)` reads this directory and returns the same ordered URLs for the same query and mode. `open_page(url)` returns the stored markdown or an absence error. Neither call spends credits.

## Writer cache

`project/artifacts/writer_cache/<key>.json` stores the raw writer response. The key is the hash of model, seed, prompt version, and the hashes of the pages in the prompt. Generate treats a cache hit as the writer output.

## Validation rules that cross entities

- A quote URL must be a kept page of the same site and split.
- An abstention's distinctive fact string must be absent from every kept page of that site.
- No normalized question has Jaccard at least 0.8 against a question in another split after the duplicate pass.
- Export reads only records that already passed these rules and the row-count ranges: train 2,000 to 3,500, val 400 to 600, test 400 to 600. The pilot directory is not an export input.

## Eval report

`project/artifacts/eval/<checkpoint>-seed<n>.json`. A slash in the checkpoint id is stored as `__`.

| Field | Rules |
|---|---|
| `seed` | Command seed |
| `checkpoint` | Hub id or local checkpoint path |
| `exact_parameter` | Mean exact match after case and whitespace normalization. Null when that type is absent |
| `multi_hop` | Mean share of `required_facts` present in the answer |
| `citation_precision` | Mean share of answerable `gold_quotes` whose quote is verbatim on the page and the answer cites that page or the quote |
| `abstention_accuracy` | Mean share of abstention rows whose answer contains "does not contain" and omits the distinctive fact |
| `total_tokens`, `tool_calls`, `wall_time_s` | Sums over every row |
| `malformed_calls`, `parsed_calls`, `total_calls` | Tool-call counts. An unparsed call is malformed |
| `quality_versus_cost` | Mean of the present per-task quality parts, plus the three cost sums |
| `per_task` | One object per row, including a low score |

A secondary block is written only when `--secondary-judge` is on. The command refuses that flag before any HTTP call, and it refuses the flag when the endpoint matches the writer. The command scores only rows whose `split` is `test`. It reads the local index and opens no socket.

## Model-gate sample

Twenty verified rows from at least two test sites in different domains. Each of those sites has a page cap of 20. The quotas across the sample are 7 exact, 6 cross-page, 5 troubleshooting, and 2 abstention. The file is `project/artifacts/model_gate/sample.jsonl` and the index is `project/artifacts/model_gate/index/`. This is not `project/artifacts/dataset/test.jsonl`. A question that is a near duplicate of a train or validation row refuses the sample and writes no winner.

## Model-gate decision

`project/artifacts/model_gate/decision.json`.

| Field | Rules |
|---|---|
| `candidates` | One entry per scored checkpoint: reliability (no malformed call, and at least one call), headroom (accuracy and abstention below 0.90, mean tool calls at least 2, mean tokens at least 100), and parse rate |
| `winner` | The reliable candidate with headroom. Order is parse rate, then tool calls, then model name. Null when none qualify or the sample overlaps train or val |
| `smoke` | Passed only after a completed step. An error, an out-of-memory, or no completed step fails. A Hopper load-time warning alone does not pass |
| `locked` | True only when `winner` is set and the smoke passed |
| `model` | The locked Hub id, or null |
| `reason` | Why the id is locked or refused |

The decision file does not edit the competition manifest or the one-page description. Those two lines change only in a later commit after a real smoke passes.
