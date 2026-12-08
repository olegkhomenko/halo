# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none
- Best-use tracks: firecrawl, white-circle, nebius, openrouter, modal
- Team lead: @olegkhomenko
- Branch of the public fork that holds the final code: <!-- named at submission -->

## What changed and why

Halo-Frugal trains a documentation research assistant that searches a saved corpus and is asked to cite the passages it uses. The dataset separates training, validation, and public-score sites. The evaluation reports answer quality, supported citations, and tool and token costs. The validation comparison selected the eight-site Halo SFT adapter for the reserved evaluation.

## Result

Exact-parameter accuracy rose from 0% to 7.14% on the 28 exact-parameter questions in each of three paired runs. Each model scored the same 80 reserved questions, and each pair used one H100. SFT generated fewer tokens and made fewer malformed calls. Multi-hop fact coverage, supported citations, and troubleshooting fact coverage fell. Total tool calls and episode time rose. Both models scored zero on abstention. The [per-seed report](../project/artifacts/eval/finalization-reserved.json) records all results and denominators.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Nothing yet. `builds_on` is empty.

## Limits

The reserved questions cover Adyen, Convex, PostHog, and Qdrant. Redistribution review of the source corpus and an anonymous rerun from pinned Hub artifacts are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @olegkhomenko, 2026-12-02
