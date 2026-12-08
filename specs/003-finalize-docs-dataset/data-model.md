# Dataset entities and validation

## Protected inputs

| Input | Current shape | SHA-256 |
| --- | --- | --- |
| `project/artifacts/dataset/train.jsonl` | 160 questions, 20 each from Stripe, DuckDB, FastAPI, uv, Cloudflare Workers, Adapty, Amplitude, and Neon | `29ab1ee38ee17eb74a8b541d303f3f174be6da16e9dadb9a37a3912f046058cc` |
| `project/artifacts/dataset/sft_warmup.jsonl` | 160 derived SFT conversations | `a66e868ff94a5a8e267d0d5c96f58b737489fdc7df269c4506a7cf27a2b5befb` |
| `project/artifacts/eval/slice/sglang.jsonl` | 11 validation questions, with a 7/3/1/0 mix | `db7436cb41e55ac6402dc5859f293fb7f090958062c1219cbd4f8a5208f35681` |
| `project/artifacts/index/sglang/documents.json` | 29 saved pages used by the SGLang score | `b930baa652115a5702531f2f162fdbfcd5a7f10321c6baada92b2580ae110c59` |
| `project/artifacts/model_gate/sample.jsonl` | 20 development questions, 11 TGI and 9 Ray | `48cf2bef145baa9a9326984e6fc823db8f3e7e3921f903e58fb4e77b912ab518` |

The historical crawl baseline tracks the 17-site cohort separately from subsequent saves.

## Site inventory

One entry per configured site. Record site ID, domain, assigned role, source URL and revision or crawl date, saved page count, eligible unique page count, accepted counts by question type, disposition and reason. Track saved, eligible, and indexed page totals independently. Include a report timestamp and record whether collection is in progress. The historical baseline remains 640 saved pages across the original 17 sites.

New sites move from uncollected or partial to collected, then to ready or excluded. Preserve each site's verified partial rows and shortfall reason. Adyen, Pydantic, and Qdrant may have saved work before entering the new workflow. Training exclusions remain explicit. SGLang has a separate accepted exception at 11 rows. TGI and Ray retain their model-selection role in the inventory.

## Question record and evidence

Keep the [existing record schema](../001-docs-dataset-pipeline/contracts/record.schema.json), including stable row IDs, site, split, question type, expected answer, required facts, and source URL and quotation pairs. Abstention rows keep the missing-fact label with no fabricated quote. Validate source domain and path against the row's own site. A question with several sources must have accessible evidence for each required fact.

Each retained passage has the canonical URL, stable passage ID, original text, and document revision or content hash. Record its offsets in the saved source. Verify that the deterministic retrieval tool can expose the supporting text within the evaluation budget. A citation point requires a citation in the final answer supported by a passage the model saw.

## Exclusion and overlap records

For an overlap record the two IDs, sites, splits, similarity and the disposition. For a shortfall record the final per-type counts after all verification, filters and deduplication. Qualifying new sites contribute exactly 7 exact-parameter, 6 multi-hop, 5 troubleshooting and 2 abstention questions. A new site whose final counts fall short contributes zero rows to the finalized split.

## Release and evaluation records

The release manifest links training inputs, question splits, source corpus, inventory and rejection report by path, SHA-256, and revision. It identifies the row and index versions that each command consumes. Record the selected adapter's job, training recipe, source-data digest, saved step and immutable artifact revision.

The evaluation report identifies model and adapter revisions, evaluator version, split, row and corpus hashes, hardware, seed and decoding settings. Each row retains the final answer, citation evidence, tool activity, budget outcome, and token counts. Aggregates record numerator or score sum, denominator and value per metric. An absent question type uses denominator zero and a null score. Preserve each seed's report alongside the comparison.
