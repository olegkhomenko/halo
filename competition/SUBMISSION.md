# Halo-Frugal · Teaching Ministral to verify documentation

## Track

- Track: `ft-mistral` · Team lead: @olegkhomenko
- Branch of the public fork that holds the final code: `work-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint: `okkkk3/halo-frugal-ministral3-8b-grpo-v2`

[Public report and examples](https://whitecircle-hackathon.lovable.app/ministral) · [Post on X](https://x.com/olegkhomenko_/status/2132380833650454595)

## What changed and why

The base model never abstained on the open holdout when the docs lacked an answer.
We trained language-only LoRA adapters in Halo 1.3.0 to search, open pages, cite evidence
and abstain. Supervised training used 2,009 documentation traces and 100 UltraChat examples.
We merged SFT checkpoint 130, trained with online GRPO and White Circle verification,
then merged GRPO checkpoint 50. On validation, Selection-3 rose from 0.102881 to 0.582363
after SFT and 0.588536 after GRPO.

## Result

The [open holdout](../project/artifacts/eval/ministral3-v2-public-holdout-3seed-reproduce.json)
covers 113 HTTPX, Click, pytest and Caddy questions. Selection-3 equally weights exact
parameter answers, multi-hop answers and correct abstentions.

| Mean of paired runs on one H100, seeds 0, 1 and 2 | Base | GRPO v2 |
| --- | ---: | ---: |
| Selection-3 | 0.002415 | 0.467040 |
| All five metrics | 0.035024 | 0.391674 |
| Turn-limit failures | 36.7 | 5.0 |
| Tool calls | 363 | 310 |

## Limits

The [public rerun](../project/artifacts/eval/public-release-seed0-comparison.json) scored
0.456573 at seed 0, down from 0.471066 as multi-hop coverage fell. We kept it separate.
All unsupported holdout prompts contained quoted phrases. No supported prompt did.
Abstention improved most under a strict wording rule. Exact parameter accuracy
remained low at 11.43%. In a separate
[paired diagnostic](../project/artifacts/eval/ministral3-v2-diagnostics.json), v2 refused
4 of 12 answerable questions without quotes and 10 with quotes. On a separate tool-free
check, GSM8K accuracy fell from 92% to 85% and v2 emitted tool markers in 7 of 20 chat
replies. The earlier 80-question reserved set was reused across model versions.

## How to reproduce

Run in the Halo 1.3.0 image on one H100. Repeat separately with seeds 1 and 2.

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

For training, run on a Docker host with two H200s, Python, PyYAML and
`huggingface_hub`. Live verification requires `WHITECIRCLE_API_KEY` and
`WHITECIRCLE_ENVIRONMENT_ID`. The launcher starts separate trainer and vLLM containers.

```bash
python project/scripts/reproduce_training.py --track ft-mistral --work-dir /tmp/halo-frugal-train-mistral
```

## What it builds on

We used Halo, Ministral 3 and `okkkk3/halo-frugal-open-docs`, including examples from
`HuggingFaceH4/ultrachat_200k`. We reused no other participant's work.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
