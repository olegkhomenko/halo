# Halo-Frugal · Qwen3-4B for documentation search

- Track: `ft-hf` · Team lead: @olegkhomenko
- Public fork branch for this entry: `work`
- Base: `Qwen/Qwen3-4B-Instruct-2507`
- Checkpoint: `okkkk3/halo-frugal-qwen3-4b-grpo-v5`

[Public report and examples](https://whitecircle-hackathon.lovable.app/qwen) · [Post on X](https://x.com/olegkhomenko_/status/2132380833650454595)

## What changed and why

The base model often answered without checking the documentation. We trained a LoRA
adapter on 1,594 conversations that demonstrate how to find, quote and cite evidence.
We merged SFT v4 checkpoint 200 and trained with online GRPO on 1,922 prompts,
using White Circle to check tool use and grounding. We selected GRPO v5 checkpoint 75
on validation. Selection-3 rose from 0.063786 to 0.529865 after SFT and 0.592651
after GRPO on the 91 validation questions.

## Results and limits

The [open holdout](../project/artifacts/eval/public-holdout-3seed-reproduce.json)
covers 113 questions from HTTPX, Click, pytest and Caddy. Selection-3 averages
exact parameter, multi-hop and abstention scores with equal weight.

| Mean on one H100 per paired run, seeds 0, 1 and 2 | Base | GRPO v5 |
| --- | ---: | ---: |
| Selection-3 | 0.016908 | 0.386738 |
| All five metrics | 0.021091 | 0.353065 |
| Tool calls | 208 | 310.7 |
| Turn-limit hits | 0 | 11.7 |

The [public rerun](../project/artifacts/eval/public-release-seed0-comparison.json) matched
all five seed-0 quality scores. Token counts varied. Most of the gain came from strict refusals.
Quoted phrases appeared in every unsupported prompt and no supported prompt.
Exact parameter accuracy remained 2.86%.
In a [separate seed-0 comparison](../project/artifacts/eval/fresh-holdout-mistral-validation.json),
SFT scored 0.347084 and GRPO scored 0.375466. False refusals rose from 7 to 14
on 89 answerable questions. Tool-free GSM8K accuracy fell from 94% to 86%.
We reused the 80-question reserved test across Qwen and Ministral versions.

## Reproduction

Run in Halo 1.3.0 on one H100. Repeat separately with seeds 1 and 2.

```bash
python project/scripts/reproduce_public_eval.py --compare-base --seed 0
```

For training, use a Linux Docker host with two H200s, Python, PyYAML and
`huggingface_hub`. Export `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENVIRONMENT_ID`.
The launcher starts separate Halo and vLLM containers. For an offline preview only,
append `--no-white-circle --dry-run`.

```bash
python project/scripts/reproduce_training.py --track ft-hf --work-dir /tmp/halo-frugal-train-qwen
```

## What it builds on

We used Halo, Qwen3 and `okkkk3/halo-frugal-open-docs`. We reused no other participant’s work.

## Acknowledgment

- Rules read and accepted by: @olegkhomenko, 2026-12-02
