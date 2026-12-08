# Validate dataset finalization

Run from the private repository root. Commands marked as planned are the interface acceptance targets. Use Python 3.12 on the Mac and the public Halo image on a supported GPU.

## Confirm the freeze

```bash
shasum -a 256 project/artifacts/dataset/train.jsonl \
  project/artifacts/dataset/sft_warmup.jsonl \
  project/artifacts/eval/slice/sglang.jsonl \
  project/artifacts/model_gate/sample.jsonl
python3.12 -B -m unittest discover -s project/tests
```

The checksums match the [protected input table](data-model.md#protected-inputs). Existing SGLang and TGI/Ray remain development inputs. Reconcile the current inventory with saved pages before any paid calls. Inspect any in-progress collections, including cached Adyen, Pydantic, and Qdrant work, before choosing a site to resume.

## Exercise validation first

Run collection and writing for one new validation site, for example Ruff, after the planned collector filters and writer profile are implemented.

```bash
python3.12 project/scripts/crawl_matrix.py --sites ruff --page-limit 40
python3.12 project/scripts/generate_dataset.py --sites ruff --profile finalization \
  --seed 0 --output-dir "$HALO_SCRATCH"
python3.12 project/scripts/finalize_dataset.py --validation-draft \
  --staged "$HALO_SCRATCH/candidates" --output-dir "$HALO_SCRATCH/validation-draft"
```

A qualifying site contributes 20 verified questions in the required mix. A thin site produces a shortfall with its verified partial records. Run the validation scoring command below with the draft manifest and inspect the SGLang and new-site transcripts for quote reachability. Regression fixtures cover a deep quotation, an opened page absent from the final answer, an exact answer with an attached citation, a missing checkpoint, and empty inputs.

To score the draft with the cached base and eight-site adapter on Modal, run this from the Mac with the Modal client installed:

```bash
python project/scripts/run_modal_eval.py --release "$HALO_SCRATCH/validation-draft/manifest.json" \
  --seed 0 --sft --output "$HALO_SCRATCH/validation-sft.json"
```

## Assemble and compare

Finish the authorized held-out sites only after the preceding checks work. Assemble the release candidate using the planned interface.

```bash
python3.12 project/scripts/finalize_dataset.py --staged "$HALO_SCRATCH/candidates" \
  --output-dir "$HALO_SCRATCH/release"
```

Check that the inventory accounts for all 28 sites. Train still contains 160 rows. Validation contains 11 existing SGLang rows plus 20 rows per qualifying new site. Each qualifying reserved site contributes 20. TGI and Ray appear only in the model-selection archive. Re-running assembly produces the same split and corpus hashes.

In the Halo image, use the planned scoring command for the pinned base, the saved eight-site SFT adapter, and the saved 50-step GRPO adapter. Compare them on validation before selecting the single public candidate.

```bash
python project/scripts/eval_model.py --split val \
  --release "$HALO_SCRATCH/release/manifest.json" \
  --checkpoint "$HALO_CHECKPOINT" --seed 0 \
  --output-dir "$HALO_SCRATCH/results"
```

Apply the [validation selection rule](contracts/finalization.md#score-a-frozen-split), inspect regressions, and record the decision before opening public scores. On the reserved release, use the same command with `--split test` and seeds 0, 1, and 2 for both models. Compare matched seeds and report all four metrics, denominators and per-seed results. An absence of improvement is a reportable outcome.

## Rehearse from a clean image

Stage the chosen model and reproducible release in a scratch directory from pinned public artifacts once publication is authorized. Repeat one paired scoring invocation in the public Halo image with anonymous downloads and a fresh cache. Check that the input hashes match, both actual checkpoints are loaded, and timing and resource use suit the rerun requirements. Save the exact command and logs for the submission handoff.
