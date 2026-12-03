#!/usr/bin/env bash
# Submit the smoke test or the SFT then GRPO run as Hugging Face Jobs.
# full starts SFT, then a vLLM server and the trainer in one network group.
# Modal cannot host that pair: weight sync uses NCCL, not an HTTPS tunnel.
# Usage: project/scripts/run_hf_job.sh {smoke|sft|grpo|full} [--model qwen3-4b] [--gpu H200] [--dry-run]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}/project/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT}"
exec python3 -c 'from halo_frugal.launch import main_hf; raise SystemExit(main_hf())' "$@"
