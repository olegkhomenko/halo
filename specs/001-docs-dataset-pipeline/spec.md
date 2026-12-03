# Feature Specification: Documentation dataset pipeline

**Feature Branch**: `work`

**Created**: 2026-12-02

**Status**: Draft

**Input**: User description: "Build the documentation scraping, cleaning, and domain-stratified dataset pipeline for Halo-Frugal, a token- and tool-call-frugal local developer-docs research agent. The pipeline covers a 7-domain, 28-site matrix, a 10,000-credit collection budget, grounded question records, judge quality gates, a fresh-site generator, a local page index, and a hub export. The public eval is the seven held-out test sites, scored by one programmatic command. A model-decision gate compares Qwen3-4B and Qwen3.5-4B before the full dataset is generated. Training itself is a later feature. The current model line stays provisional until that gate locks it."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Collect the 28-site corpus (Priority: P1)

A teammate points the collector at the fixed 28-site matrix and receives a cleaned local copy of each site's documentation, inside a hard page budget, with a manifest of what was spent and saved. An interrupted run can be started again and does not pay twice for pages already saved.

**Why this priority**: Every later row, judge check, and fresh-site run depends on a real, cleaned corpus. Without it there is nothing to inspect and nothing to train on.

**Independent Test**: Run the collector on one site with a small page limit, stop it, run it again, and confirm the second run adds only missing pages, the manifest counts match the saved pages, and the saved text still contains headings, code, tables, and the page address.

**Acceptance Scenarios**:

1. **Given** an empty local cache and a site in the matrix with a page limit of 120, **When** the teammate collects that site, **Then** the collector discovers addresses first, scrapes at most 120 documentation pages, keeps only pages with usable text, and the manifest records credits spent, HTTP status, pages kept, pages dropped, skipped paths, and start and finish times.
2. **Given** a site collection that stopped after some pages were saved, **When** the teammate runs the same collection again, **Then** saved pages are reused, those pages are not requested again, and the manifest shows the resumed run.
3. **Given** the full 28-site matrix, **When** the teammate collects every site at the configured limit, **Then** total credits spent on that collection are at most 3,400 and at least 6,600 of the 10,000-credit budget remain.
4. **Given** a page that is forbidden, missing, empty, or a duplicate of another kept page, **When** the collector cleans the site, **Then** that page is dropped, the drop reason is recorded, and the kept pages still contain their headings, code blocks, tables, feature flags, and canonical addresses.
5. **Given** a discovered address whose path is a changelog, a blog, or another excluded section, **When** the teammate collects that site, **Then** that address is not scraped and the manifest counts it as skipped before the page fetch.
6. **Given** `--pilot` and two or three chosen sites, **When** the teammate runs the pilot, **Then** each chosen site yields 20 verified rows, the pilot output is separate from the published dataset, and the credit spend is recorded against the same budget.
7. **Given** a primary site that keeps fewer than 30 cleaned pages and a configured backup for that slot, **When** collection finishes inside the credit cap, **Then** the backup replaces the primary when the backup keeps at least 30 cleaned pages, and the manifest records the substitution.

---

### User Story 2 - Write grounded questions for each site (Priority: P1)

A teammate turns the cleaned pages of the train, validation, and test sites into question records. Each question needs the documentation to answer, cites a real passage from the saved pages, and sits in the split that belongs to its site. The four question types stay in balance on every site.

**Why this priority**: The competition entry is a research agent. Judges score the training rows, and a row that is generic, uncited, or answerable from memory does not count as a useful example.

**Independent Test**: Generate records for one train site and confirm each answerable quotation entry appears in its own cited page, every required fact appears in at least one entry, the site's split is `train`, and the four type shares sit within 5 percentage points of the targets.

**Acceptance Scenarios**:

1. **Given** a cleaned train site, **When** records are generated, **Then** every record has an id, domain, site, split `train`, question type, question, answer, one to three required facts when the question is answerable, the cited page addresses, a list of quotation entries, and an answerable flag.
2. **Given** an answerable record, **When** the quotation check runs, **Then** each entry's quote has at least 40 characters and is an exact substring of the cleaned page at that entry's address, and every required fact appears in at least one entry.
3. **Given** any site, **When** generation finishes, **Then** about 35% of its rows are exact parameter, default, or limit lookups, about 30% are cross-page synthesis, about 25% are troubleshooting or caveat questions, and about 10% are unanswerable abstentions, each within 5 percentage points.
4. **Given** a cross-page question, **When** the record is checked, **Then** `gold_quotes` has at least two entries from distinct saved pages and the answer uses a fact from more than one of them.
5. **Given** an unanswerable question, **When** the record is checked, **Then** the answerable flag is false, the required facts are empty, `gold_quotes` is an empty list, the cited pages were examined, and the distinctive fact the question asks for does not appear in that site's cleaned pages.
6. **Given** the same cleaned pages and the same generation seed, **When** generation is run a second time, **Then** the record ids, questions, answers, facts, quotations, and addresses match the first run.
7. **Given** the model-decision gate has not yet locked a winner, **When** the teammate generates the published train, validation, or test splits, **Then** generation refuses and names the missing gate. **Given** `--pilot`, **When** the teammate generates the pilot, **Then** the pilot rows are written without a locked model.

---

### User Story 3 - Prove the rows are clean enough to judge (Priority: P1)

A judge, or the teammate preparing the submission, can show that training rows do not copy validation, test, or fresh rows, that every quotation is real, and that a random sample of 100 training rows is readable and specific.

**Why this priority**: The competition discards a dataset that fails the manual sample, the contamination checks, or the fresh-item check. These gates are part of the dataset, not a later extra.

**Independent Test**: Run the quotation check, the duplicate check, and the 100-row report on a finished dataset and confirm each writes a pass or a named failure.

**Acceptance Scenarios**:

1. **Given** a finished dataset, **When** the quotation check runs, **Then** every quote in an answerable row's `gold_quotes` is found verbatim in the saved page named by that entry, every required fact appears in at least one entry, and every unanswerable row has an empty `gold_quotes` list and an absent fact, or the check names the failing record id.
2. **Given** rows in more than one split, **When** the duplicate check runs, **Then** no question in one split is an exact copy or a near-duplicate of a question in another split, and the report lists any pair that was removed.
3. **Given** a training set and a published sample seed, **When** the inspection report is generated, **Then** it contains 100 distinct training rows, or every training row if there are fewer than 100, and each line shows the question, the answer, each quotation entry, the addresses, the type, the site, and the quotation-check result.
4. **Given** a training question that is a near-duplicate of a validation, test, or fresh question, **When** the duplicate check resolves the pair, **Then** the copy in the less held-out split is the one removed, and the removal is recorded.

---

### User Story 4 - Generate a fresh eval from a new site (Priority: P2)

A judge points a single command at one or more documentation sites that are not in the 28-site matrix, sets a page limit, and receives fresh evaluation rows in the same record shape, plus a local index of the pages just collected.

**Why this priority**: The competition checks that a gain still holds on documentation the training set never saw. This command is the judges' independent fresh-items check. It is separate from the public eval set, which is the seven held-out test sites.

**Independent Test**: Run `generate_fresh_eval.py` on one documentation address outside the matrix with a page limit of 10 and confirm the output rows use split `fresh`, pass the same quotation and duplicate checks, and a second run on the saved pages does not request those pages again.

**Acceptance Scenarios**:

1. **Given** a documentation address that is not one of the 28 sites and a page limit, **When** the judge runs the fresh-items command, **Then** the command collects at most that many pages, cleans them with the same rules as the matrix, builds a local index, and writes rows with split `fresh` and the same fields as the matrix rows.
2. **Given** an address that belongs to one of the 28 sites, **When** the judge runs the fresh-items command, **Then** the command refuses the address and does not spend credits.
3. **Given** fresh rows whose questions copy train, validation, or test questions, **When** the duplicate check runs, **Then** those fresh rows are rejected, the pairs are reported, and the existing train, validation, and test files stay unchanged.

---

### User Story 5 - Look up a saved page without spending credits (Priority: P2)

During later training and during a judge rerun, the agent can search the saved pages for one split and open a saved page by its address. The same query returns the same ordered pages every time. A separate live-search mode exists and is off unless someone asks for it.

**Why this priority**: The training task is to answer from the documentation with few lookups. Those lookups have to be fast, repeatable, and free of further collection credits so a rerun does not depend on a live service.

**Independent Test**: Build the index for one split, run the same query twice, open the first result, and confirm both queries return the same addresses in the same order and the opened text is the cleaned page.

**Acceptance Scenarios**:

1. **Given** a built index for the training split, **When** a query is issued twice, **Then** both replies list the same saved pages in the same order and opening a listed address returns that page's cleaned text.
2. **Given** an address that is not in the index, **When** someone opens it, **Then** the lookup reports that the page is absent and does not call the live collection service.
3. **Given** live search is left off, **When** training or a judge rerun looks up pages, **Then** no collection credits are spent. **Given** live search is turned on, **When** a lookup misses the local index, **Then** the credit spend is added to the same manifest before the call is made.

---

### User Story 6 - Export the dataset for review (Priority: P3)

A teammate exports the train, validation, test, and any fresh rows to a dataset repository with a card a reviewer can read. The repository stays private until the teammate asks to make the submission public.

**Why this priority**: Judges and the later training job need one published copy of the rows. The export is useless until the gates in the earlier stories pass, so it follows them.

**Independent Test**: Export a small fixture dataset to a private repository and confirm the card names the competition, the source sites, the splits, and the record fields, and that the uploaded rows match the local rows.

**Acceptance Scenarios**:

1. **Given** gates for quotation, duplicates, and the inspection sample have passed, **When** the teammate exports the dataset, **Then** the repository contains those splits, the card states that the dataset is for the White Circle Halo Competition, and the card lists the domains, sites, splits, and record fields.
2. **Given** an export during development, **When** the repository is created, **Then** it is private. It becomes public only after the teammate says to publish it.
3. **Given** a quotation, duplicate, or sample-size gate has not passed, **When** the teammate asks to export, **Then** the export is refused and the failing gate is named.

---

### User Story 7 - Score a checkpoint with one programmatic command (Priority: P1)

A judge, and the teammate, score the unmodified base checkpoint and a trained checkpoint with one command. The scored rows are the seven held-out test sites, one per domain, which share no pages and no questions with the train or validation sites. The command reads the local page index, takes a seed, and reports the same primary numbers on a repeat run.

**Why this priority**: The post-training track is judged on one eval command that scores the base model and the trained model. The test sites are already held out of training, so they are the public eval set. The fresh-site command stays available for the judges' separate fresh-items check.

**Independent Test**: Point the command at a fixture test index and a fixture test split, run it twice with the same seed and the same stand-in checkpoint, and confirm the metric block matches, the run opens no network connection, and the command still completes when Halo's own tree is the unmodified `base_commit`.

**Acceptance Scenarios**:

1. **Given** the published test split from the seven test sites and the local test index, **When** the teammate runs the eval command with a seed and a checkpoint, **Then** the command scores only that split, reads pages only from the local index, and writes exact or normalized match on parameter lookups, required-facts coverage on cross-page rows, verbatim citation precision against `gold_quotes`, abstention accuracy on unanswerable rows, and cost per resolved task (`total_tokens`, `tool_calls`, `wall_time_s`) plus the quality-versus-cost picture.
2. **Given** the same seed, the same checkpoint, and the same local index, **When** the command runs again, **Then** every primary number matches the first run.
3. **Given** a checkout whose Halo package, scripts, examples, and lockfile match `base_commit`, **When** the eval command runs, **Then** it completes using the `project/` runner and the local index. It needs no API key and no network.
4. **Given** the unmodified base checkpoint and a trained checkpoint, **When** each is scored, **Then** both runs use that same command and differ only by the checkpoint argument. Every measured point is reported, including a point where the trained checkpoint is worse.
5. **Given** the optional second-opinion scorer is left off, **When** the command runs, **Then** the primary block contains only the programmatic metrics. **Given** that scorer is turned on, **When** the command runs, **Then** its numbers are labeled secondary, they come from a service other than the question writer, and they stay out of the headline comparison.

---

### User Story 8 - Lock the base model before the full dataset (Priority: P1)

Before the published dataset is generated, a teammate runs the programmatic eval with no training on both `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, in instruct mode with thinking off, on one small held-out sample. The winner is the model whose tool calls parse cleanly and that still has room to improve. A five-minute Halo training smoke on that winner has to finish before `extra.model` and the Model line are written.

**Why this priority**: The model choice fixes the chat template and the comparison pool. Choosing it after the full dataset exists would freeze the wrong format. A high zero-shot score with broken tool calls, or with no room left to cut cost, is the wrong base for a frugal agent.

**Independent Test**: Run the gate on a fixture sample with two stand-in models, one that emits well-formed tool calls and one that does not, and confirm the reliable model is selected when it also has headroom, the published splits are still absent, and no model id is written until a recorded smoke step has passed.

**Acceptance Scenarios**:

1. **Given** cleaned pages from held-out test sites and no published train, validation, or test file yet, **When** the teammate runs the gate, **Then** both models answer the same small sample at the same seed, with thinking off, and the sample's questions do not appear in any later train or validation row.
2. **Given** both zero-shot reports, **When** the winner is chosen, **Then** the choice records tool-format reliability and remaining headroom on accuracy, abstention, and a 40–60% cut in tool calls and tokens. The higher raw zero-shot score loses when its tool calls are malformed or when it has no room left on those targets.
3. **Given** a chosen winner, **When** the Halo smoke runs, **Then** it completes at least one training step within five minutes of launch once the weights are on disk, using Halo as it exists at `base_commit`. A winner of `Qwen/Qwen3.5-4B` uses a layout that family already trains (data-parallel or FSDP2, including LoRA) and still has to finish that step on Hopper. `Qwen/Qwen3-4B` uses the shipped 4B LoRA recipe's existing settings.
4. **Given** the smoke errors, runs out of memory, or finishes with no training step, **When** the gate result is recorded, **Then** `extra.model` and the Model line stay unchanged. The other candidate can be locked only after the same smoke passes for it.
5. **Given** a passing smoke for the winner, **When** the model id is locked, **Then** `competition/submission.yaml` `extra.model` and the Model line in `competition/SUBMISSION.md` are updated together and name that one Hub id. Until that lock, the model line stays provisional.

---

### Edge Cases

- A primary site keeps fewer than 30 cleaned pages. The collector tries the configured backup for that slot, still inside the page limit and the credit cap. A backup that keeps at least 30 cleaned pages replaces the primary, and the manifest records the substitution. With no qualifying backup, generation stops for that slot and reports the shortfall. It does not pad the slot with thin or repeated questions.
- The next site would push the matrix collection past 3,400 credits. The collector refuses that site and leaves the earlier sites as they are.
- The collection service is briefly unavailable. The run retries a saved page at most three times, then stops with the failing address in the manifest. Pages already saved stay saved.
- Two pages share a canonical address, or their cleaned text matches. One page is kept and the other is dropped as a duplicate.
- Cleaning would remove a heading, a code block, a table, or a feature flag while stripping a repeated navigation or footer block. Those parts stay.
- A page is not in English. It is dropped and counted, because the matrix questions are English technical questions.
- An answerable quotation entry is shorter than 40 characters, its quote is not in the page at its own address, or a required fact appears in none of the entries. The record is rejected and does not enter the published set.
- A single-page answerable row has more or fewer than one quotation entry, or a cross-page row has fewer than two entries from distinct pages. The record is rejected.
- An unanswerable question's distinctive fact does appear somewhere in that site's cleaned pages. The record is rejected.
- A site cannot reach its row quota with records that pass the quotation check. The run stops and reports how many verified rows of each type it had. It does not lower the bar and it does not copy rows from another site.
- The same question is generated twice inside one site. One copy is kept, chosen by the smaller record id.
- A fresh-site run is given no address, a page limit below 1, or a page limit that would exceed the credits still unused. The command refuses to start and names the reason.
- The local index is asked to search a split that has no saved pages. It reports the empty split and returns no hits.
- The export is asked to publish while the repository is still private and the teammate has not asked for a public copy. It stays private.
- The eval command is pointed at train, validation, or fresh rows. It refuses and scores only the published test split.
- The eval command is asked to open a network connection or read an API key. It refuses.
- The model-gate sample shares a question with a train or validation row. The gate refuses and writes no winner.
- Neither candidate emits clean tool calls, or neither has headroom on accuracy, abstention, and cost. The gate locks no model.
- The five-minute smoke is started before the weights are local and the download itself exceeds five minutes. The download wait is recorded separately. The five-minute budget starts when the training process has the weights and must contain at least one completed step.
- The optional second-opinion scorer is pointed at the same service that wrote the questions. The command refuses to turn it on.

## Requirements *(mandatory)*

### Site matrix

Each domain has two train sites, one validation site, and one test site. A site's rows use only that site's split. Test sites are collected with the others so the credit spend is known, and their rows are generated only after the question writer is frozen. Validation rows may be read while the writer is still being adjusted. Test rows may not.

| Domain | Train | Validation | Test |
|---|---|---|---|
| LLM inference and serving | vLLM `https://docs.vllm.ai`, Ollama `https://docs.ollama.com` | SGLang `https://docs.sglang.ai` | Hugging Face TGI `https://huggingface.co/docs/text-generation-inference` |
| Cloud and serverless compute | Modal `https://modal.com/docs`, Cloudflare Workers `https://developers.cloudflare.com/workers` | Fly.io `https://fly.io/docs` | Ray `https://docs.ray.io` |
| Payments and billing | Stripe `https://docs.stripe.com`, Paddle `https://developer.paddle.com` | Lemon Squeezy `https://docs.lemonsqueezy.com` | Adyen `https://docs.adyen.com` |
| Python tooling and frameworks | uv `https://docs.astral.sh/uv`, FastAPI `https://fastapi.tiangolo.com` | Ruff `https://docs.astral.sh/ruff` | Pydantic `https://docs.pydantic.dev` |
| Data, vector, and scraping | DuckDB `https://duckdb.org/docs`, Firecrawl `https://docs.firecrawl.dev` | Polars `https://docs.pola.rs` | Qdrant `https://qdrant.tech/documentation` |
| Mobile subscriptions and analytics | Adapty `https://adapty.io/docs`, Amplitude `https://amplitude.com/docs` | RevenueCat `https://www.revenuecat.com/docs` | PostHog `https://posthog.com/docs` |
| Databases and backend services | Supabase `https://supabase.com/docs`, Neon `https://neon.tech/docs` | Turso `https://docs.turso.tech` | Convex `https://docs.convex.dev` |

### Functional Requirements

- **FR-001**: The collector MUST crawl only the primary sites in the site matrix, a configured backup for a slot whose primary keeps fewer than 30 cleaned pages, and addresses a person passes to the fresh-items command.
- **FR-002**: The collector MUST cap each matrix site at 120 scraped pages and MUST cap the whole matrix collection, including discovery and any backup that is actually fetched, at 3,400 credits. One discovery call costs one credit. One scraped page costs one credit. The collector MUST refuse a fetch that would cross the cap.
- **FR-003**: The collection credential MUST be read from the environment. It MUST NOT be written into the saved pages, the manifest, the dataset, or the repository.
- **FR-004**: Each site collection MUST be resumable. Pages already saved for that site MUST be reused and MUST NOT be requested again.
- **FR-005**: Saved pages for the matrix MUST live under `project/raw_crawl/<domain>/<site>/`. Large generated files MUST live under `project/artifacts/`. Both areas MUST stay out of version control, and the repository ignore list MUST contain `project/raw_crawl/` and `project/artifacts/`. Scripts, the site matrix, the record definition, and the generation settings MUST stay in version control.
- **FR-006**: The manifest MUST record, for each site run, the domain, site, split, root address, whether the site is a primary or a backup substitution, page limit, credits spent on discovery and on scraping, pages kept, pages dropped by reason, paths skipped before scraping, HTTP status counts, start time, finish time, and how many times the run was resumed.
- **FR-007**: Cleaning MUST drop pages that are forbidden, missing, empty, or duplicates by canonical address or cleaned text. It MUST remove repeated navigation and footer text. It MUST keep headings, code blocks, tables, feature flags, and the canonical address.
- **FR-008**: The Ollama root MUST be `https://docs.ollama.com`. It MUST use the same discovery, path filter, and page limit as every other site.
- **FR-009**: Pages that are not English MUST be dropped and counted in the manifest.
- **FR-010**: Each published record MUST contain `id`, `domain`, `site`, `split`, `question_type`, `question`, `answer`, `required_facts`, `gold_urls`, `gold_quotes`, and `is_answerable`. `gold_quotes` is a list of entries, and each entry has `url` and `quote`.
- **FR-011**: `split` MUST be one of `train`, `val`, `test`, or `fresh`. Matrix rows MUST use the split of their site. Fresh rows MUST use `fresh`.
- **FR-012**: `question_type` MUST be one of `exact_parameter`, `multi_hop`, `troubleshooting`, or `abstention`.
- **FR-013**: On every site, the published shares MUST sit within 5 percentage points of 35% exact parameter, 30% cross-page, 25% troubleshooting, and 10% abstention.
- **FR-014**: A question MUST require a detail from the saved documentation, such as a current flag, default, limit, error, or caveat, so that a small model cannot reliably answer it from memory.
- **FR-015**: An answerable record MUST have `is_answerable` true, one to three required facts, and a non-empty `gold_quotes`. A single-page answerable row (`exact_parameter` or `troubleshooting`) MUST have exactly one entry. A cross-page row (`multi_hop`) MUST have at least two entries whose `url` values are distinct. Every entry's `quote` MUST be at least 40 characters and an exact substring of the cleaned page at that entry's `url`. Every required fact MUST appear in at least one entry. `gold_urls` MUST be the distinct entry addresses in first-seen order, and every address MUST be a saved page of that site.
- **FR-016**: An abstention record MUST have `is_answerable` false, an empty `required_facts` list, an empty `gold_quotes` list, and one or more examined `gold_urls`. The distinctive fact named in the question MUST be absent from that site's cleaned pages. The answer MUST say that the documentation does not contain the fact.
- **FR-017**: Record ids MUST be unique across the dataset and MUST be the same when generation is repeated on the same cleaned pages with the same seed.
- **FR-018**: The same cleaned pages and the same seed MUST produce the same questions, answers, facts, quotations, addresses, types, and ids. Writer outputs MUST be cached with the corpus so a repeat run does not call the writer again.
- **FR-019**: The released training set MUST contain 2,000 to 3,500 rows. The validation set and the test set MUST each contain 400 to 600 rows.
- **FR-020**: If a site cannot fill its quota with records that pass FR-015 and FR-016, the run MUST stop and report the shortfall by type. It MUST NOT pad, copy, or relax the checks.
- **FR-021**: The quotation check MUST accept a dataset only when every record satisfies FR-015 or FR-016, and it MUST name each failing id.
- **FR-022**: The duplicate check MUST reject exact copies and near-duplicates of questions across different splits. Near-duplicate means a similarity score of at least 0.8. When a pair crosses splits, the row in the less held-out split is removed, in the order fresh, then test, then val, then train. Removals MUST be listed. Inside one split, the smaller id is kept.
- **FR-023**: A fresh row that duplicates a train, validation, or test row MUST be rejected. The fresh command MUST NOT delete or rewrite the existing train, validation, or test files to cure that pair.
- **FR-024**: The inspection report MUST sample 100 training rows with a recorded seed, or all training rows when fewer than 100 exist, and MUST show the question, answer, each `gold_quotes` entry, addresses, type, site, answerable flag, and quotation-check result for each.
- **FR-025**: Test-site rows MUST be generated only after the writer settings used for the training and validation rows are frozen. Later edits to those settings MUST NOT regenerate the test split unless the teammate asks for a full regeneration, which the manifest MUST record.
- **FR-026**: The fresh-items command `generate_fresh_eval.py` MUST accept one or more documentation addresses and a page limit, MUST refuse any address that belongs to the 28-site matrix, MUST collect and clean within that limit, MUST build a local index of those pages, and MUST emit `fresh` rows that satisfy FR-010 through FR-016 and FR-023.
- **FR-027**: The local index MUST be built per split from that split's cleaned pages. A search MUST return the same ordered addresses for the same query and the same index. Opening an address MUST return that page's cleaned text or a clear absence. The default lookup path MUST NOT spend collection credits.
- **FR-028**: Live collection search MUST stay off unless a run turns it on. When it is on, the credit cost MUST be checked against the unused budget and recorded in the manifest before the call.
- **FR-029**: The hub export MUST upload the published splits and a dataset card. The card MUST say the dataset is for the White Circle Halo Competition, MUST name the source sites, and MUST describe the splits and the record fields. The repository MUST stay private until the teammate asks to make it public.
- **FR-030**: The export MUST refuse to run while FR-021, FR-022, or the row counts in FR-019 are unmet, and MUST name the failing gate.
- **FR-031**: Halo's own training code MUST stay unchanged by this feature. Pipeline code MUST live under `project/src/halo_frugal/`. Operator commands MUST live under `project/scripts/`. No file under `halo/`, `scripts/`, `examples/`, `pyproject.toml`, or `uv.lock` is part of this feature.
- **FR-032**: For each site, the collector MUST discover addresses with Firecrawl `map`, MUST drop addresses whose paths match the excluded sections before any scrape, and MUST scrape only the remaining documentation addresses with Firecrawl `scrape`, up to the page limit. Excluded sections include changelogs and blogs. A forbidden or missing response MUST be dropped and MUST NOT be scraped again on resume.
- **FR-033**: `--pilot` MUST collect and generate a small subset of two or three sites, MUST stop at 20 verified rows per chosen site, MUST write that output apart from the published dataset, and MUST record its credit spend in the same manifest. The pilot exists for early inspection and a later training smoke test.
- **FR-034**: The site configuration MAY name one optional backup address per slot. When a primary site keeps fewer than 30 cleaned pages, the collector MUST try that backup under the same page limit and the credit cap in FR-002. A backup that keeps at least 30 cleaned pages replaces the primary for that slot. The published matrix still has one site per slot. If no backup qualifies, the run MUST stop and report the shortfall for that slot.
- **FR-035**: The public eval set MUST be the seven test sites in the site matrix, one per domain. Those sites' pages and questions MUST have zero overlap with the train sites and the validation sites. `finetune.eval_data` MUST name that test split. `generate_fresh_eval.py` MUST remain the judges' fresh-items command and MUST NOT be the public eval set.
- **FR-036**: The eval command MUST score one named checkpoint on the published test split. It MUST be deterministic for a fixed seed, checkpoint, and local test index. It MUST read pages only from that index. It MUST NOT open a network connection and MUST NOT read an API key. It MUST complete on a tree whose Halo package, scripts, examples, and lockfile match `base_commit`, because the runner lives under `project/` and does not import Halo. The unmodified base checkpoint and the trained checkpoint MUST be scored by the same command, changing only the checkpoint argument.
- **FR-037**: The primary eval report MUST include exact or normalized match for `exact_parameter` rows, required-facts coverage for `multi_hop` rows, verbatim citation precision for answerable `gold_quotes` entries, abstention accuracy for unanswerable rows, and cost per resolved task as `total_tokens`, `tool_calls`, and `wall_time_s`, together with the quality-versus-cost comparison. Every measured point MUST be written, including a regression.
- **FR-038**: A second-opinion language-model scorer MUST stay off unless the run turns it on. When it is on, its output MUST be labeled secondary, MUST come from a service other than the question writer, and MUST stay out of the headline comparison.
- **FR-039**: Before any published train, validation, or test split is generated, the programmatic eval MUST be run with no training on both `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, in instruct mode with thinking off, on one shared held-out sample. `--pilot` MAY run before that gate. The sample MUST be drawn from test sites, MUST contain at least 20 verified rows and all four question types, MUST live apart from the published test split, and MUST NOT share a question with a later train or validation row.
- **FR-040**: The winner MUST be the candidate with clean tool-format reliability and with post-training headroom. Reliability means a higher share of tool calls that parse to the declared lookup actions. Headroom means zero-shot accuracy and abstention still have room to rise, and zero-shot tool calls and tokens are high enough that a 40–60% reduction is a real training target. The raw zero-shot quality score MUST NOT decide the winner on its own. If neither candidate satisfies both conditions, the gate MUST lock no model.
- **FR-041**: The winning Hub id MUST NOT be written to `extra.model` or to the Model line until a Halo training smoke on that model has completed at least one optimizer step within five minutes of the training start, with weights already local, on unmodified Halo at `base_commit`. For `Qwen/Qwen3.5-4B` the smoke MUST use data-parallel or FSDP2, including LoRA, and MUST still complete that step where the family's Hopper linear-attention backward is in use. For `Qwen/Qwen3-4B` the smoke MUST follow the shipped 4B LoRA recipe's existing settings. A smoke that errors, runs out of memory, or records no step leaves both fields unchanged.
- **FR-042**: After FR-041 passes, `extra.model` and the Model line MUST be updated in the same commit and MUST name the same Hub id. Dataset cards, the checkpoint, and the writeup, when they are published, MUST name that same id. The generation settings for the published splits MUST be frozen for that model's instruct template with thinking off.

### Key Entities

- **Site**: One documentation source in the matrix, a backup for a matrix slot, or a fresh run. Attributes: domain, name, root address, split, page limit, optional backup address, and whether this copy replaced its primary. A site has many saved pages and many question records.
- **Saved page**: One cleaned documentation page. Attributes: canonical address, domain, site, cleaned text, HTTP status, drop reason when dropped, collection time. A page belongs to one site.
- **Crawl manifest**: The ledger of collection runs. Attributes: per-site credits, status counts, page counts, timestamps, resume count, and any later live-search spend.
- **Question record**: One evaluation or training item. Attributes: the fields in FR-010. `gold_quotes` holds `{url, quote}` entries: one for a single-page answerable row, at least two from distinct pages for a cross-page row, and none for an abstention. `required_facts` holds one to three exact identifiers, values, or flags on an answerable row, and is empty on an abstention. Every required fact appears in at least one quotation entry.
- **Inspection report**: A readable sample of training records plus the result of the quotation check, tied to a sample seed.
- **Page index**: A deterministic lookup structure over the cleaned pages of one split, used to search and to open a page by address.
- **Eval report**: The primary score for one checkpoint on the published test split. Attributes: seed, checkpoint id, the four quality metrics in FR-037, `total_tokens`, `tool_calls`, `wall_time_s`, and the quality-versus-cost comparison. An optional secondary block is present only when the second-opinion scorer is on.
- **Model-gate sample**: A small verified set from held-out test sites, stored apart from the published test split, shared by both zero-shot runs.
- **Model-gate decision**: The reliability and headroom comparison for the two candidates, the smoke result, and either the locked Hub id or a recorded refusal to lock.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A reviewer can take the 100-row inspection report and judge every row as specific, grounded in a real documentation page, and free of generic filler. The report contains 100 training rows once the training set is large enough.
- **SC-002**: 100% of `gold_quotes` entries appear word for word in the saved page named by that entry, every required fact appears in at least one entry, and 100% of abstention rows have an empty `gold_quotes` list and name a fact that is absent from that site's saved pages. Any miss is a failed dataset.
- **SC-003**: The duplicate check reports zero exact or near-duplicate question pairs across train, validation, test, and fresh.
- **SC-004**: The 28-site collection spends at most 3,400 credits and leaves at least 6,600 credits of the 10,000-credit budget unused.
- **SC-005**: The published dataset holds 2,000 to 3,500 training rows, 400 to 600 validation rows, and 400 to 600 test rows, and every site's four question types sit within 5 percentage points of 35%, 30%, 25%, and 10%.
- **SC-006**: Repeating generation on the same saved pages and the same seed yields the same records. Repeating a finished site collection spends zero additional credits for pages already saved.
- **SC-007**: Given a documentation site outside the 28, one fresh-items command produces rows in the same shape with split `fresh`, and those rows pass the same quotation and duplicate checks as the matrix rows.
- **SC-008**: A lookup on a built index returns the same ordered pages on a second identical query, and opening a cited address returns the cleaned page without spending a collection credit.
- **SC-009**: A reviewer can open the dataset card and see the competition name, the source sites, the splits, and the record fields. Until the teammate asks to publish, a person without access cannot open the repository.
- **SC-010**: One eval command, repeated with the same seed and the same checkpoint on the local test index, reports the same primary metrics, reads no API key, and opens no network connection. The scored rows are the seven test sites only.
- **SC-011**: `extra.model` and the Model line change only after both zero-shot reports and a passing five-minute smoke are recorded for the chosen Hub id, and both fields then name that same id.
- **SC-012**: The duplicate check reports zero exact or near-duplicate question pairs between the model-gate sample and the train and validation splits, and zero between the published test split and those two splits.

## Assumptions

- The collection service is Firecrawl, because that is the competition best-use platform and the source of the 10,000-credit budget. Discovery uses `map` and costs one credit per site no matter how many links come back. Page fetch uses `scrape` and costs one credit per scraped page. The crawl-everything endpoint is not used, so changelog, blog, and other excluded paths are dropped from the map before they can spend a scrape credit.
- Excluded path segments are `changelog`, `blog`, `blogs`, `news`, `careers`, `legal`, and `privacy`. A site may add segments. Documentation paths stay.
- The default page limit is 110 scraped pages per matrix site, with a hard cap of 120. Twenty-eight sites at one map call plus 110 scrapes cost 3,108 credits. The hard program cap remains 3,400, which leaves room for a small number of backup fetches. A backup that would cross the cap is refused.
- `--pilot` defaults to three train sites from different domains: vLLM, Stripe, and DuckDB. Each site is capped at 40 scraped pages and 20 verified rows: 7 exact, 6 cross-page, 5 troubleshooting, and 2 abstention. Pilot files go under `project/artifacts/pilot/` and are not the published dataset. Pilot credits count toward the 10,000-credit budget.
- The row targets that fill SC-005 are 180 verified rows on each of the 14 train sites (2,520) and 70 verified rows on each validation site and each test site (490 and 490). Train quotas are 63 exact, 54 cross-page, 45 troubleshooting, and 18 abstention. Validation and test quotas are 25, 21, 17, and 7.
- Near-duplicate similarity is a shingle comparison. A score of 0.8 or higher is a duplicate. Planning may use any method that enforces that outcome.
- The local index ranks by keyword relevance, and it offers a second mode that mixes keyword relevance with meaning similarity. Both modes return the same order for the same corpus and the same query.
- Questions are written by one configured external model. The model name and version are recorded on the dataset card and in the generation settings. Outputs are cached. The default sample seed for the 100-row report is 0.
- Domain and site folder names are stable short labels, one per row of the site matrix, so `project/raw_crawl/<domain>/<site>/` is the same on every machine.
- Backup addresses are optional and unset until the participant names them. A backup is a substitute for one slot, not an extra published site. A primary that keeps fewer than 30 cleaned pages cannot fill its quota, so the collector tries the backup. With no qualifying backup, the run stops for that slot rather than inventing questions.
- This feature produces the dataset, the checks, the fresh-site command, the page index, and the export. It does not train the model, design rewards, or change Halo's trainers. Gemma 4, if it is trained later, is a separate submission and reuses this dataset.
- Third-party documentation stays attributed to its source site on the dataset card. The published rows contain short quotations needed to grade an answer.
- No other team's private corpus or question set is reused. `builds_on` stays empty until the participant names published work this pipeline copies.
- The participant publishes the hub repository. The export script prepares a private repository and stops there.
- The public eval set is the published test split (seven sites, one per domain). The fresh-site command is the judges' separate check on sites outside the matrix. Public benchmarks are context only and are not scored.
- The model-gate sample is 20 verified rows from at least two test sites in different domains, with a page cap of 20 scraped pages on each of those sites, quotas 7 exact, 6 cross-page, 5 troubleshooting, and 2 abstention. It is stored under the model-gate artifact directory and is not the published test split.
- Both candidates are the instruct checkpoints `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, run with thinking off. The Model line already written in `competition/SUBMISSION.md` is provisional until FR-041 and FR-042 lock a winner.
- Tool calls in the eval are lookups on the local index: search the saved pages, then open one saved page by address. A call that does not parse to one of those actions counts as malformed.
- Normalized match ignores letter case and surrounding whitespace. Citation precision is the share of answerable quotations that are exact substrings of the cited saved page. Abstention accuracy is the share of unanswerable rows whose answer refuses and does not invent the missing fact. Required-facts coverage is the share of required facts that appear in the answer.
- The five-minute smoke uses a config under `project/` and an entry point that already exists at `base_commit`. It trains on a handful of pilot rows long enough to complete one optimizer step. It does not change Halo.
- The optional second-opinion scorer is not part of the headline result and is not required for the gate.
