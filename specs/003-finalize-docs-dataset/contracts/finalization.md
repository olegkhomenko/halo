# Finalization command contracts

These are the interfaces to implement. The current crawl and writer commands still manage their existing modes.

## Collect and write held-out sites

Use `python project/scripts/crawl_matrix.py --sites SITE[,SITE...] --page-limit 40` for named sites. In the finalization workflow, allow the six new validation sites and five reserved score sites in the spec. Work against one crawl manifest with one writer at a time. Read saved pages before issuing requests. Treat path-scoped documentation and Markdown aliases consistently. Keep request attempts, newly saved pages and eligible unique pages as separate counts. A partially collected site can resume from existing input. A completed site can reuse its saved files.

Use `python project/scripts/generate_dataset.py --sites SITE[,SITE...] --profile finalization --seed SEED --output-dir SCRATCH` for the new writing mode. It writes one candidate JSONL and a shortfall record per site under `SCRATCH/candidates` and writer responses under `SCRATCH/writer_cache`. A shortfall includes discovered, verified, duplicate and accepted counts by type and the failure reason. A failed cache read, absent credential for a required request, or invalid input exits nonzero. Use `--cache-only` to require cached responses.

## Assemble and verify a candidate

```text
python project/scripts/finalize_dataset.py --staged SCRATCH/candidates --output-dir SCRATCH/release
```

Read existing protected files, the saved corpus, and staged candidates. Compare their identities to the recorded training and SGLang freeze. Write `train.jsonl`, `val.jsonl`, `test.jsonl`, inventories and rejection records, source passage files, and a release manifest. The scope comes from the spec's explicit site lists. The earlier export profile remains available independently.

Pass `--validation-draft` during development to assemble SGLang and qualifying staged validation rows before the reserved sites are ready. This mode produces validation inputs and their manifest. Test scoring and public export require the final profile.

Rows from a new site qualify only after source, eligibility, duplicate, and per-type quota checks. Emit exclusion data for underfilled sites and continue. A changed protected file, invalid final record, unresolved overlap, validation without any newly accepted site, or empty public split prevents release success. Final output becomes visible only after gates pass. Repeating assembly with identical inputs yields identical split and corpus digests. Include current snapshot metadata separately so its timestamp does not change the payload identity.

## Score a frozen split

```text
python project/scripts/eval_model.py --split {val,test} --release SCRATCH/release/manifest.json \
  --checkpoint STAGED_MODEL_OR_ADAPTER --seed SEED --output-dir SCRATCH/results
```

The production entry point loads a real model. Base and adapter each point to locally staged snapshots at verified revisions. An adapter uses the staged revision of its named base. Stage the tokenizer and any required model files with those inputs. Model downloads, when needed, happen before inference and use the committed public artifact references. The scorer itself uses local files and runs with live search, external judges and telemetry disabled.

The command checks the release manifest and exact eligible-row and corpus digests. Unknown or empty splits, a wrong model revision, missing artifacts, and mismatched row/index files fail clearly. Test mode accepts the reserved score release only. At the recorded budget, the tool exposes deterministic passages from the verified local snapshot. The report distinguishes observed passages from explicit answer citations. Prompt, tools, decoding and budget are shared by both models.

Reports include exact-parameter, multi-hop, abstention and supported citation scores with denominators. Include troubleshooting breakdown, actual generated tokens and tool-call counts as diagnostics. Use null for empty strata. Preserve row-level outcomes and seed reports, including zero-success attempts and cost timeouts.

Use validation seed 0 and one common profile to nominate an adapter. Compare the unweighted mean of exact-parameter, multi-hop, and abstention scores over available strata. Break ties on supported citation score, then generated tokens per attempted question. For a complete tie prefer the eight-site SFT adapter, the candidate with a prior held-out run. This rule selects a candidate for the public comparison. Claim an improvement only from the measured public results and report any tradeoffs.

## Stage a public rerun

The submission wrapper uses one interpreter command to fetch the pinned public release and chosen model snapshot into scratch, verify their digests, and invoke the scoring command. A clean judge checkout must be able to run the same scorer against either frozen model without any provider mount, live recrawl, credentials, or package installation. Use the submission's evaluation script with the original Halo image to score the untouched base model. Verify the wrapper against the organizer's clean-checkout procedure before setting the manifest command.

The dataset publication step uses the finalization profile and publishes the validated question and corpus bundle as one release revision. It includes the competition dataset card, source versions, provenance, and license information. Participant authorization is required to publish.

```bash
python project/scripts/export_dataset.py --profile finalization --release SCRATCH/release/manifest.json \
  --source-rights SCRATCH/source-rights.json --repo OWNER/DATASET
python project/scripts/reproduce_eval.py --dataset OWNER/DATASET --dataset-revision DATASET_SHA \
  --base-model Qwen/Qwen3-4B-Instruct-2507 --base-revision BASE_SHA --split test --seed 0 --scratch SCRATCH
```

For the trained side add `--adapter OWNER/MODEL --adapter-revision ADAPTER_SHA`. The source-rights file maps each documentation origin to `source_version`, `license`, and `redistribution_evidence`.
