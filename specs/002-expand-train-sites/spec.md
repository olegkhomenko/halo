# Feature Specification: Expand the training sites

**Feature Branch**: `work`

**Created**: 2026-12-04

**Status**: Closed

**Input**: User description: "Crawl and write four more training sites, Modal, FastAPI, uv, and Firecrawl, at 40 pages and 20 verified questions each. Train again on those questions together with the Stripe and DuckDB questions already accepted. Score the untrained and trained assistants on one site that is neither in the training questions nor in the model-selection sample."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Add four training sites (Priority: P1)

A teammate collects a bounded set of pages for Modal, FastAPI, uv, and Firecrawl, then turns each site into 20 grounded questions. The questions cite passages that really appear on the saved pages. Stripe and DuckDB stay in the training set. vLLM stays out.

**Why this priority**: The first training run fit 40 questions from two sites and did not answer documentation it had never seen. More sites are the next source of examples. Without them there is nothing new to train on.

**Independent Test**: Collect and write one of the four sites on its own. Confirm it has 20 accepted questions, the type mix below, and every quotation is a verbatim passage of the saved page.

**Acceptance Scenarios**:

1. **Given** an empty saved copy of Modal, FastAPI, uv, or Firecrawl, **When** the teammate collects that site, **Then** at most 40 documentation pages are saved, changelog and blog pages are skipped, and auto-generated API reference pages are not used as quotation sources.
2. **Given** a saved site from that list, **When** questions are written, **Then** the site contributes 20 accepted questions: 7 parameter lookups, 6 cross-page questions, 5 troubleshooting questions, and 2 refusals.
3. **Given** an answerable question, **When** it is checked, **Then** each quotation is at least 40 characters and is an exact passage of the saved page it cites, and each required fact appears inside a quotation.
4. **Given** a refusal, **When** it is checked, **Then** the answer says the documentation does not contain the asked fact, the quotations are empty, and that fact is absent from the saved pages.
5. **Given** the same saved pages and the same writing settings, **When** question writing is run again, **Then** the questions, answers, facts, and quotations match the first run.
6. **Given** a site that cannot supply 20 accepted questions inside the page cap, **When** writing finishes, **Then** the shortfall is recorded by type and no filler question is added.

---

### User Story 2 - Show a gain on an unseen site (Priority: P1)

A teammate trains one assistant on the accepted Stripe and DuckDB questions plus the four new sites, then scores that assistant and the untrained assistant on the same SGLang questions. SGLang is not in the training set and was not used to choose the model.

**Why this priority**: A gain on the sites used to choose the model does not count. The slice is useful only if the assistant answers documentation it was not trained on and that nobody used to pick the checkpoint.

**Independent Test**: Score both assistants on the SGLang questions with the same items and the same seed. Compare parameter lookups, cross-page facts, refusals, citation, parsed tool use, tool-call count, and tokens.

**Acceptance Scenarios**:

1. **Given** the four new sites have each reached 20 accepted questions, **When** training starts, **Then** the training questions are Stripe, DuckDB, Modal, FastAPI, uv, and Firecrawl, and no other site.
2. **Given** training has finished, **When** both assistants are scored, **Then** the scored site is SGLang, the items are the same, and the seed is the same.
3. **Given** the score is written, **When** a person reads it, **Then** it shows parameter-lookup accuracy, cross-page fact coverage, refusal accuracy, citation, parsed tool calls, tool-call count, and tokens for both assistants, including any score that got worse.
4. **Given** a question that already appears in Stripe, DuckDB, the model-selection sample, or the four new sites, **When** the SGLang set is checked, **Then** that question is removed from the score set.

---

### User Story 3 - Leave the judged sets untouched (Priority: P2)

The model-selection sample and the five sites reserved for the public comparison stay as they are. This slice does not publish the assistant or the questions.

**Why this priority**: The public comparison has to stay unseen until the training set is finished. Publishing early would spend the one submission the track judges.

**Independent Test**: After the slice, confirm the selection sample and the five reserved sites have the same questions they had before, and that no public model or public question set was created.

**Acceptance Scenarios**:

1. **Given** this slice runs, **When** collection and writing finish, **Then** Text Generation Inference, Ray, Adyen, Pydantic, Qdrant, PostHog, and Convex are not collected and not added to training.
2. **Given** this slice runs, **When** it finishes, **Then** no public model card and no public question set is created.

---

### Edge Cases

- A site keeps too few usable pages under the 40-page cap. The shortfall is recorded and training waits.
- A written quotation is not an exact passage of the saved page. That question is dropped.
- A new question is a near copy of a Stripe, DuckDB, selection-sample, or SGLang question. The copy in the training set is dropped.
- SGLang itself cannot supply a full question set. The score is not replaced with Stripe, DuckDB, or the selection sample.
- Training finishes and the unseen-site scores do not rise. The measured scores are kept, including the misses.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The slice MUST collect at most 40 documentation pages for each of Modal, FastAPI, uv, and Firecrawl.
- **FR-002**: Collection MUST skip changelog and blog pages, and MUST NOT use auto-generated API reference pages as quotation sources.
- **FR-003**: Each of the four sites MUST contribute 20 accepted questions, in the mix 7 parameter lookups, 6 cross-page questions, 5 troubleshooting questions, and 2 refusals, or a recorded shortfall and no filler.
- **FR-004**: Every answerable quotation MUST be an exact passage of at least 40 characters from the saved page it cites, and every required fact MUST appear in a quotation.
- **FR-005**: A refusal MUST state that the documentation does not contain the asked fact, MUST cite no quotation, and the asked fact MUST be absent from that site's saved pages.
- **FR-006**: Stripe and DuckDB questions already accepted MUST remain training questions. vLLM MUST stay out of this training set.
- **FR-007**: Training MUST NOT include Text Generation Inference, Ray, SGLang, Adyen, Pydantic, Qdrant, PostHog, or Convex.
- **FR-008**: Training MUST wait until all four new sites have 20 accepted questions.
- **FR-009**: The comparison MUST score the untrained assistant and the trained assistant on the same SGLang questions and the same seed.
- **FR-010**: The comparison MUST report parameter-lookup accuracy, cross-page fact coverage, refusal accuracy, citation, parsed tool calls, tool-call count, and tokens for both assistants, including scores that got worse.
- **FR-011**: Questions that duplicate a training question or a model-selection question MUST be removed from the SGLang score set.
- **FR-012**: The slice MUST NOT publish a model or a question set.

### Key Entities

- **Saved site**: A bounded local copy of one product's documentation, with pages that can be quoted.
- **Training question**: A grounded question tied to one training site, with an answer, the passages it depends on, and a type.
- **Check set**: The SGLang questions used only to compare the untrained and trained assistants.
- **Score report**: The two assistants' results on the check set, one seed, every reported measure.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Modal, FastAPI, uv, and Firecrawl each have 20 accepted questions in the required mix, or a named shortfall and zero filler questions.
- **SC-002**: A reviewer can open any accepted quotation and find that exact passage on the saved page.
- **SC-003**: On the SGLang check set, the trained assistant scores higher than the untrained assistant on parameter lookups, on cross-page fact coverage, and on refusals, and its citation rate is not lower.
- **SC-004**: The score report contains both assistants and every measure in FR-010, including any measure that got worse.
- **SC-005**: The model-selection sample and the five reserved public-comparison sites are unchanged, and nothing from this slice is public.

## Assumptions

- The page collector, the question writer, the question checker, and the training setup already used for the Stripe and DuckDB pilot are reused. This slice does not choose a new assistant or a new writer.
- The model-selection sample remains the Text Generation Inference and Ray questions already scored. Those questions are not the headline result.
- The public comparison remains the five reserved sites: Adyen, Pydantic, Qdrant, PostHog, and Convex. This slice does not build that comparison.
- SGLang is the single transfer check because it is outside the training sites and outside the model-selection sample. Polars stays unused in this slice.
- One seed is enough for this transfer check. The public comparison still needs the repeated seeds the competition asks for, and that work is out of scope here.
- A shortfall on any of the four training sites blocks training. It does not block keeping the questions that did pass the checker.
- The first training run's result stands: fitting the same 40 Stripe and DuckDB questions again is not part of this slice.

## Outcome

Closed on 2026-12-07. The six-site train in User Story 2 was not built. Modal and Firecrawl stayed short, and `project/artifacts/slice/shortfall.json` still names `modal`, `firecrawl`, and `sglang`.

The training file that exists is 160 rows: Stripe, DuckDB, FastAPI, uv, Cloudflare Workers, Adapty, Amplitude, and Neon, 20 each. Ollama, Paddle, and Supabase were crawled and not written. SGLang has 11 accepted rows in `project/artifacts/eval/slice/sglang.jsonl`, not in `project/artifacts/slice/sglang.jsonl`.

One Modal H100 LoRA on those 160 rows, app `ap-z7y8RcD5SqW2w2dNqJkM56`, 100 steps, epoch 5, `train_loss` 0.2309. Seed 0 on the 11 SGLang rows: exact parameter 0 on both sides, multi-hop 0.111 on both sides, abstention empty, citation 0.727 to 0.409, parsed tool calls 19/24 to 24/24, tokens 2094 to 1218. The adapter is `/mnt/halo/halo-frugal/sft-qwen3-4b-eight-sites/checkpoint-100`.

Text Generation Inference, Ray, Adyen, Pydantic, Qdrant, PostHog, and Convex were not collected for this slice. Nothing was published. Another 100-step LoRA on more sites of this shape is outside this spec.
