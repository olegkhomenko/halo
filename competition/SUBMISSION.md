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

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

Nothing yet. `builds_on` is empty.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @olegkhomenko, 2026-12-02
