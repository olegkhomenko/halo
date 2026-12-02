# Research: Documentation dataset pipeline

Decisions for the host pipeline under `project/`. Sources checked on 2026-12-02: Firecrawl's map page (https://docs.firecrawl.dev/features/map) and scrape page (https://docs.firecrawl.dev/features/scrape).

## Decision: Discover with map, then scrape filtered URLs

**Decision**: For each site, `POST https://api.firecrawl.dev/v2/map` once, drop excluded paths locally, then `POST https://api.firecrawl.dev/v2/scrape` for each kept URL up to the page limit. Request markdown only.

**Rationale**: The map page says one map call costs 1 credit however many links it returns. The scrape page says one markdown scrape costs 1 credit, and extra formats or PDF parsing cost more. Filtering before scrape is what keeps changelog, blog, and other non-doc URLs off the bill. A site-wide crawl would spend a credit on those pages before we could drop them.

**Alternatives considered**: Firecrawl `/crawl` with `includePaths` and `excludePaths` still schedules the crawl as one job and is harder to resume page by page from a local manifest. Scraping without a map would guess URLs. Both lose the credit bound the spec requires.

## Decision: Markdown scrape options

**Decision**: Scrape body is `{"url", "formats": ["markdown"], "onlyMainContent": true}`. The local cleaner still drops non-English pages, empty pages, duplicates, and repeated nav lines, and it refuses to drop headings, fenced code, or tables.

**Rationale**: `onlyMainContent` removes the site chrome Firecrawl can see. The spec's cleaner is the check that headings, code, tables, and flags survive. JSON mode and PDF parsing add credits (JSON +4, PDF +1 per PDF page), so they stay off. Non-HTML suffixes and `.pdf` are excluded in the path filter.

**Alternatives considered**: Raw HTML plus a local readability pass duplicates Firecrawl's markdown conversion and spends the same credit. Requesting HTML and markdown doubles nothing on the credit table only when both are in one scrape, but the pipeline stores one markdown document. One format is enough.

## Decision: Credit ledger

**Decision**: The manifest stores `map_credits` and `scrape_credits` per site. A URL already present as a saved response is not scraped again and adds no credit. Transport failures and HTTP 429 retry up to 3 times. HTTP 403 and 404 are stored as drops and are not retried. A call that would push the matrix total past 3,400 is refused before it is sent. Default scrape limit is 110 pages per site. Hard per-site cap is 120.

**Rationale**: 28 map calls plus 28 times 110 scrapes is 3,108 credits. The 3,400 cap leaves 292 credits for backups that actually qualify. The spec refuses a fetch that would cross the cap.

**Alternatives considered**: Counting only successful 200 pages would hide credits spent on 403s. Those responses still cost a scrape, so they count.

## Decision: Path filter

**Decision**: After map, keep a URL only when its host is the site host (no extra subdomains unless `sites.json` says so), its path does not contain a segment in `changelog`, `blog`, `blogs`, `news`, `careers`, `legal`, `privacy`, and its suffix is not an image, archive, or pdf. Sort the survivors by path, then take the first `page_limit` that are not already saved. The sort makes a rerun pick the same URLs.

**Rationale**: Map order is not a contract. A stable sort is. Excluding those segments matches the spec's assumption and avoids spending scrapes on posts and job pages.

**Alternatives considered**: A per-site allow-list of prefixes is more accurate and also more work before any crawl. The shared deny-list plus an optional per-site `include_prefixes` field in `sites.json` is the escape hatch when a site's docs live under `/docs` only.

## Decision: Ollama root

**Decision**: The Ollama slot root is `https://docs.ollama.com`. It uses the same map, filter, and limit as every other slot.

**Rationale**: The spec replaced the GitHub tree URL. A docs host does not need a special crawler.

**Alternatives considered**: Keeping the GitHub tree needed path limits and HTML-versus-markdown handling that the rest of the matrix does not need.

## Decision: Backup substitution

**Decision**: `sites.json` may set `backup_url` on a slot, default null. After the primary is cleaned, if fewer than 30 pages were kept and `backup_url` is set and the credit cap allows the backup's map plus its scrapes, collect the backup into `project/raw_crawl/<domain>/<site>__backup/`. If the backup keeps at least 30 pages, the manifest sets `active_root` to the backup and `substituted` to true. Generation reads `active_root` only. A failed primary is left on disk so resume does not pay for it again.

**Rationale**: The spec requires a substitute, not a second published site, and it requires a stop when no backup qualifies. No backup URL is invented in the repo. The participant fills one in when a real crawl comes back thin.

**Alternatives considered**: Automatically picking a lower page limit hides a thin site. Merging primary and backup pages mixes two products in one slot.

## Decision: Pilot

**Decision**: `--pilot` on the crawl and generate scripts selects `vllm`, `stripe`, and `duckdb`, limits each to 40 scrapes, and stops at 20 verified rows with quotas 7, 6, 5, and 2. Output goes to `project/artifacts/pilot/` and does not write `train.jsonl`. Credits are still added to the manifest and the 10,000-credit budget.

**Rationale**: The spec's assumption names those three sites and those quotas. A separate directory keeps a smoke sample from being exported as the competition dataset.

**Alternatives considered**: A random site sample would change between machines. Three fixed train sites from three domains are enough to inspect question quality and to feed a later GRPO smoke test.

## Decision: gold_quotes

**Decision**: Replace the single quotation with `gold_quotes`, a list of `{"url", "quote"}`. `exact_parameter` and `troubleshooting` have exactly one entry. `multi_hop` has at least two entries with different URLs. `abstention` has an empty list and a non-empty `gold_urls` of pages that were examined. `gold_urls` on an answerable row is the distinct quote URLs in first-seen order. Every quote is at least 40 characters and an exact substring of the cleaned markdown at its own URL. Every string in `required_facts` appears in at least one quote.

**Rationale**: One quotation cannot be verbatim in two pages. The list keeps the verbatim check local to each page and still forces a cross-page row to use two pages.

**Alternatives considered**: A single quote plus a second loose citation would let a multi-hop row cite a page it never quoted. The check would pass for the wrong reason.

## Decision: Question writer

**Decision**: One chat-completions client. Environment variables `WRITER_BASE_URL`, `WRITER_API_KEY`, and `WRITER_MODEL`. Temperature 0. The raw response is cached under `project/artifacts/writer_cache/` keyed by the hash of the model, the seed, the prompt version, and the page hashes. A second generate on the same pages reads the cache and does not call the writer. The writer returns candidate JSON rows. `verify.py` drops any row that fails the quote or abstention check. Generation stops with a shortfall report when the verified rows cannot fill the quota.

**Rationale**: The spec requires the same rows for the same pages and seed, and it requires a cache so the repeat does not call the model. Nebius and OpenRouter both expose this HTTP shape, which matches two best-use platforms. The model id is copied onto the dataset card. It is not hardcoded, because the participant chooses the writer later.

**Alternatives considered**: A template filler with no model produces brittle questions and still needs a reviewer. Calling the model without a cache breaks the repeatability check the moment the provider changes a token.

## Decision: Near-duplicate check

**Decision**: Normalize the question (lowercase, collapse whitespace). Exact match is string equality of that form. Near-duplicate is a 64-permutation MinHash over word 5-shingles, Jaccard estimate at least 0.8. Across splits, keep the row in the more held-out split, in the order fresh, test, val, train. Inside one split, keep the smaller id. A fresh row that collides is rejected and the existing split files are not rewritten.

**Rationale**: The spec sets 0.8 and the removal order. A few dozen lines of pure Python avoid a `datasketch` install and keep the host tests free of extra packages.

**Alternatives considered**: Embedding cosine needs a model download and will not match across machines. Difflib ratio is slower and has no agreed threshold in the spec.

## Decision: Local index

**Decision**: Build a BM25 index per split (k1 = 1.5, b = 0.75) over the cleaned markdown, stored as JSON under `project/artifacts/index/<split>/`. `search_docs` returns URLs, titles, scores, and a snippet. `open_page` returns the cleaned markdown for a URL in that index. The hybrid mode adds a second score: cosine of character 3-gram vectors over identifier-like tokens (flags, error codes, parameter names). The blend is fixed at 0.7 BM25 and 0.3 n-gram cosine. Both modes are pure functions of the corpus.

**Rationale**: Judge reruns and the later trainer must not spend Firecrawl credits and must not download an embedding model. The n-gram channel rewards shared flags and error strings, which is the technical overlap this dataset is about.

**Alternatives considered**: `rank-bm25` is a small dependency with the same formula. Owning the formula keeps the test pinned to k1 and b. A neural embedding was rejected because the weight file is large, the score can change with the library build, and the spec's rerun has to be deterministic.

## Decision: Live search

**Decision**: Off unless the operator passes `--live`. Before the call, the client checks that the unused credits are at least `live_search_credits` in `sites.json` (default 2) and records that hold. The call is `POST /v2/search`. If the response reports a different credit cost, the manifest stores both numbers and the command exits non-zero when the response cost is higher than the hold and the budget is then exceeded.

**Rationale**: The spec says the spend is recorded before the call and that live search stays off for training and judge reruns. A configurable hold avoids baking in a price that Firecrawl can change. I did not re-check the search price page for this plan.

**Alternatives considered**: A silent local fallback when live search fails would hide an empty index. The command fails instead.

## Decision: Hub export

**Decision**: `export_dataset.py` runs the quote check, the duplicate check, and the row-count check, then uploads JSONL splits and a generated dataset card with `huggingface_hub`. The repo is created private. `--public` is required to change visibility, and the script still asks for that flag rather than reading a default. The card states the White Circle Halo Competition, lists sites and splits, and names the writer model from the generation manifest.

**Rationale**: `huggingface_hub` is imported only inside the export script so crawl and verify stay stdlib. The spec refuses export when a gate fails, and it stays private until the participant publishes.

**Alternatives considered**: Committing the JSONL would fight the gitignore rule and the 10 MB file guidance if a split grows. The Hub copy is the published dataset.

## Decision: Tests without Halo

**Decision**: unittest fixtures cover the cleaner, the path filter, the credit cap, resume, `gold_quotes` rules, abstention rejection, MinHash removal, backup substitution, pilot quotas, and index stability. The Firecrawl client accepts a transport callable. Tests pass a fake transport.

**Rationale**: The host has no usable Halo environment. A test that imports `torch` or `halo` would not run here and would couple the pipeline to the toolkit.

**Alternatives considered**: pytest fixtures are fine inside the Halo image and unnecessary on the host. Unittest is already on Python 3.12.
