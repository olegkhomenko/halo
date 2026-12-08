# Feature Specification: Finalize the documentation dataset

**Feature Branch**: `work`

**Created**: 2026-12-07

**Status**: Draft

**Input**: User description: "based on all that please check what I should do with data to finalized dataset"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Freeze the training questions (Priority: P1)

A teammate closes the training set. It stays the 160 accepted questions from the eight sites whose pages were clean enough to write: Stripe, DuckDB, FastAPI, uv, Cloudflare Workers, Adapty, Amplitude, and Neon. Twenty questions come from each site. No further training site is added.

**Why this priority**: More questions of the same shape did not teach the assistant to answer documentation it had never seen. Adding the leftover scraped sites would spend the remaining effort on training rows that the held-out score does not need. The training set has to be stable before any new held-out questions are written, so those new questions can be checked against a fixed list.

**Independent Test**: Open the training set and the exclusion list. Confirm the training set has 160 questions, 20 from each of the eight named sites, and that every other scraped site is named on the exclusion list with a reason.

**Acceptance Scenarios**:

1. **Given** the 160 accepted training questions, **When** the training set is frozen, **Then** it contains only Stripe, DuckDB, FastAPI, uv, Cloudflare Workers, Adapty, Amplitude, and Neon, with 20 questions each.
2. **Given** pages already saved for vLLM, Modal, Firecrawl, Ollama, Paddle, and Supabase, **When** the training set is frozen, **Then** none of those pages become new training questions, and each site is listed with the reason it stays out.
3. **Given** a request to collect those six sites again, **When** the freeze is in force, **Then** the same addresses are not fetched again.

---

### User Story 2 - Write a real validation set (Priority: P1)

A teammate can check a trained assistant on documentation that was never in the training questions. The check is larger than the 11 SGLang questions, and it includes questions whose answer is that the documentation does not contain the fact.

**Why this priority**: The 11 SGLang questions are the only held-out questions written so far. They have no abstention questions, so a check on them cannot say whether the assistant refuses a missing fact. The other six validation sites were never collected. Scoring the training questions would only repeat material the assistant already saw.

**Independent Test**: Produce questions for one of the six uncollected validation sites and confirm it has 20 accepted questions in the required mix, every quotation appears on a saved page from that site, and no question is a near copy of a training question or of the 11 SGLang questions.

**Acceptance Scenarios**:

1. **Given** no saved pages for Fly.io, Lemon Squeezy, Ruff, Polars, RevenueCat, or Turso, **When** validation is built, **Then** each of those sites is collected at 40 pages and written to 20 accepted questions, with 7 exact-parameter, 6 multi-hop, 5 troubleshooting, and 2 abstention.
2. **Given** the 11 SGLang questions already accepted, **When** validation is built, **Then** those 11 stay as they are, SGLang is not rewritten, and its missing abstention count is reported as empty rather than as zero.
3. **Given** a new validation question that repeats a training question or a SGLang question, **When** the duplicate check runs, **Then** the new question is left out and the pair is recorded.
4. **Given** a validation site that cannot reach 20 accepted questions, **When** writing finishes, **Then** the site is left out of the finalized validation set, the count by question type is reported, and no question is copied in to fill the gap.

---

### User Story 3 - Write the public score set once (Priority: P2)

A judge, and the teammate, can score the untouched assistant and the trained assistant on questions from sites that were never used to train and never used to choose the assistant. That score is the one reported for the hand-in.

**Why this priority**: A public result has to come from documentation the training set never saw, and from questions that were not used to pick the assistant. tgi and ray were already used for that choice. The five remaining test sites were reserved and have not been collected.

**Independent Test**: Produce questions for one of the five reserved test sites and confirm the site was not in the training set or the model-choice sample, the questions pass the same quotation check as validation, and the score report separates exact-parameter, multi-hop, troubleshooting, and abstention.

**Acceptance Scenarios**:

1. **Given** no saved pages for Adyen, Pydantic, Qdrant, PostHog, or Convex, **When** the public score set is built, **Then** each site is collected once at 40 pages and written to 20 accepted questions in the same 7, 6, 5, and 2 mix.
2. **Given** the 20 tgi and ray questions already used to choose the assistant, **When** the public score set is built, **Then** those questions stay out of the public score and out of the training set.
3. **Given** a finished public score set, **When** the untouched assistant and the trained assistant are scored, **Then** the report gives exact-parameter, multi-hop, abstention, and citation separately, and it does not lead with one blended quality number.
4. **Given** a test site that cannot reach 20 accepted questions, **When** writing finishes, **Then** that site is left out, the shortfall is reported, and the remaining sites still form the public score set.

---

### User Story 4 - Show the final inventory (Priority: P2)

A teammate, and later a judge, can see one inventory of what was saved, what became questions, and what was left out. The finalized sets are not published until the quotation check and the cross-split duplicate check both pass.

**Why this priority**: Six hundred forty saved pages look like a finished dataset, but most of them never became questions. The inventory is what stops a later reader from treating scraped pages as held-out questions.

**Independent Test**: Read the inventory alone and account for every scraped site as training, validation, public score, model-choice sample, or excluded, with a row count or a reason.

**Acceptance Scenarios**:

1. **Given** the 17 scraped sites and the 11 sites that were never scraped, **When** the inventory is written, **Then** each site appears once, with its split, its saved page count or the fact that it was never scraped, and either its accepted question count or the reason it has none.
2. **Given** a quotation that is not a verbatim passage of the saved page it cites, **When** the final check runs, **Then** the finalized sets are not closed and the failing question is named.
3. **Given** all checks pass, **When** the dataset is handed in, **Then** the training, validation, and public score questions are public, name their source sites, and contain no question that appears in more than one split.

### Edge Cases

- A newly collected site keeps fewer than 30 useful pages after duplicate markdown addresses and error pages are dropped. That site is reported and is not padded with thin pages or with questions from another site.
- Writing a site produces some accepted questions but fewer than 20. The accepted questions are kept on disk with the shortfall note, and they do not enter the finalized split.
- SGLang remains at 11 questions with no abstention question. Any average that includes abstention says the abstention count is empty. It does not treat empty as zero.
- A near copy is found between the training set and a new held-out question. The held-out question is the one removed. The frozen training question stays.
- Someone asks to score the trained assistant on the 160 training questions and call that the result. That score is not the validation result and not the public result.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The finalized training set MUST be exactly the 160 accepted questions from Stripe, DuckDB, FastAPI, uv, Cloudflare Workers, Adapty, Amplitude, and Neon, 20 from each site.
- **FR-002**: The finalized training set MUST NOT gain questions from vLLM, Modal, Firecrawl, Ollama, Paddle, or Supabase. Each of those sites MUST be listed with the reason it stays out: vLLM was only a pilot, Modal and Firecrawl never filled 20 accepted questions, and Ollama, Paddle, and Supabase saved pages that are mostly interface listings, duplicate markdown addresses, or an error page.
- **FR-003**: Sites already scraped MUST NOT be fetched again at the same addresses. A later collection of a new site MUST drop duplicate markdown addresses and known error addresses before it spends its page cap.
- **FR-004**: Validation MUST add Fly.io, Lemon Squeezy, Ruff, Polars, RevenueCat, and Turso. Each included site MUST contribute 20 accepted questions: 7 exact-parameter, 6 multi-hop, 5 troubleshooting, and 2 abstention, drawn from 40 saved pages.
- **FR-005**: The 11 accepted SGLang questions MUST remain the SGLang portion of validation. SGLang MUST NOT be rewritten. Its abstention count MUST stay empty in every report.
- **FR-006**: A validation or public-score site that finishes below 20 accepted questions MUST be excluded from the finalized split. The shortfall MUST name how many questions of each type were accepted. Questions MUST NOT be copied from another site to fill the quota.
- **FR-007**: The public score set MUST be built only from Adyen, Pydantic, Qdrant, PostHog, and Convex, each at 40 pages and 20 accepted questions in the same mix as FR-004, except where FR-006 excludes a short site.
- **FR-008**: The 20 tgi and ray questions used to choose the assistant MUST stay out of the training set, the validation set, and the public score set.
- **FR-009**: Every accepted question MUST cite a verbatim passage of a saved page from its own site. An abstention question MUST name the missing fact and MUST NOT invent a passage.
- **FR-010**: No finalized question in one split may be an exact copy or a near copy of a question in another split. When a pair is found, the question in the less held-out split is the one removed, except that a frozen training question is kept and the new held-out question is removed.
- **FR-011**: The inventory MUST account for all 28 matrix sites. For each site it MUST show the split, whether pages were saved, the saved page count when pages exist, and either the accepted question count or the exclusion reason.
- **FR-012**: The public score MUST report exact-parameter, multi-hop, abstention, and citation separately for the untouched assistant and the trained assistant. It MUST NOT lead with a single blended quality number. It MUST score only the public score set.
- **FR-013**: The training set, the validation set, and the public score set MUST NOT be called final until FR-009 and FR-010 pass. The handed-in questions MUST be public and MUST name their source sites.

### Key Entities

- **Saved site**: One documentation source. It has a split (training, validation, public score, model choice, or never collected), a saved page count, and either accepted questions or an exclusion reason.
- **Training set**: The 160 frozen questions from the eight included training sites. It is the only material a training run may learn from.
- **Validation set**: The 11 SGLang questions plus the accepted questions from the six validation sites that reach the quota. It is for checking an assistant before the public score. It is not the public score.
- **Public score set**: The accepted questions from the five reserved test sites that reach the quota. It is the only set used for the hand-in comparison.
- **Model-choice sample**: The 20 tgi and ray questions. They stay stored and they stay unused by the finalized sets.
- **Exclusion note**: The reason a scraped site did not become finalized questions.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The frozen training set contains 160 questions, 20 from each of the eight included sites, and zero questions from any other site.
- **SC-002**: The inventory names all 28 matrix sites, and the saved-page total for the 17 already scraped sites remains 640. No already saved address is fetched again.
- **SC-003**: Each included new validation site contributes 20 accepted questions in the 7, 6, 5, and 2 mix. The six site names are Fly.io, Lemon Squeezy, Ruff, Polars, RevenueCat, and Turso. SGLang still contributes 11, with abstention reported empty.
- **SC-004**: Each included public-score site contributes 20 accepted questions in that same mix. The five site names are Adyen, Pydantic, Qdrant, PostHog, and Convex. tgi and ray contribute zero questions to that set.
- **SC-005**: A cross-split check reports zero exact or near copies among the finalized training, validation, and public score questions.
- **SC-006**: Every accepted quotation is a verbatim passage of the saved page it cites. A reader can open one inventory page and see, for every matrix site, the page count and either the question count or the exclusion reason.
- **SC-007**: The public comparison reports four separate results for the untouched assistant and for the trained assistant. A site that missed its quota is named and is absent from those results, rather than filled with stand-in questions.

## Assumptions

- The full published targets, 180 questions on each of 14 training sites and 70 questions on each validation and test site, stay out of this finalization. The working size is the 160 questions already accepted, plus 20 questions on each new held-out site that can fill that quota.
- The assistant compared in the public score is the one already trained on the frozen 160 questions. This specification does not add another training run.
- "Near copy" means the same check already used when a new question repeats an accepted question closely enough that one of them must be dropped.
- New collections use 40 pages and the 20-question mix because that is the size already used for the accepted training sites. Pages that are duplicate markdown addresses or error pages do not count toward the 40.
- The five headline test sites stay uncollected until this finalization collects them once. They are not a place to try another training idea first.
- Ollama, Paddle, and Supabase are not repaired in this finalization. Repairing them would only create more training questions, which FR-002 refuses.
- The hand-in is still due before the competition close. Validation is built before the public score set so a failed check does not spend the reserved test sites.
