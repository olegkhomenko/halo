# Firecrawl contract

The client in `project/src/halo_frugal/firecrawl_client.py` is the only caller. It reads `FIRECRAWL_API_KEY` and sends `Authorization: Bearer <key>`. The key is not written to disk.

Prices below are from Firecrawl's docs on 2026-12-02.

## Map

`POST https://api.firecrawl.dev/v2/map`

```json
{
  "url": "https://docs.ollama.com",
  "limit": 5000,
  "sitemap": "include",
  "includeSubdomains": false
}
```

One call costs 1 credit regardless of how many links return. The client stores the link list under the site directory before scraping. A resumed run reuses that list and does not call map again.

The local path filter then drops segments `changelog`, `blog`, `blogs`, `news`, `careers`, `legal`, and `privacy`, plus image, archive, and pdf suffixes, plus any `extra_exclude_segments` on the slot. Dropped links are counted as `paths_skipped` and are not scraped.

## Scrape

`POST https://api.firecrawl.dev/v2/scrape`

```json
{
  "url": "https://docs.ollama.com/some/page",
  "formats": ["markdown"],
  "onlyMainContent": true
}
```

One markdown scrape costs 1 credit. The client does not request JSON mode, screenshots, or PDF parsing.

A page is a transport success when Firecrawl returns HTTP 200 and `success: true`. The page outcome is `data.metadata.statusCode`. Status 403 and 404 are dropped as `forbidden` or `missing`, counted in `scrape_credits`, and not retried. Transport errors and HTTP 429 retry up to 3 times with backoff. The saved body is the cache key for resume: the same URL is not scraped again.

Before each map or scrape in a matrix run, the client checks `spent_credits + 1 <= 3400`. If not, it does not send the request.

## Search (optional live mode)

`POST https://api.firecrawl.dev/v2/search`

Used only when a lookup command is started with `--live`. The client records a hold of `live_search_credits` (default 2) in the manifest before the call. Training and `build_index.py` do not call this endpoint.

## What the client does not call

`/crawl` and `/batch/scrape` are not used. They would fetch excluded paths or make resume depend on a remote job id.
