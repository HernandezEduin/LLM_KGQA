#!/usr/bin/env bash
set -euo pipefail

# Evaluation on KGQA iterative navigation on a small subset of questions.
source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"
MAX_QUESTIONS=10 navigation_run mquake_single original configs/models/qwen3.json zero-shot
MAX_QUESTIONS=10 navigation_run mquake_single original configs/models/qwen3.json one-shot

# Evaluation using MQuAKE (ToG-style navigation)
python kgqa_tog.py \
    --model-config configs/models/qwen3.json \
    --dataset mquake_single \
    --hops n \
    --width 3 \
    --max-depth 4 \
    --neighborhood-threshold 20 \
    --num-retain-entity 5 \
    --context-window 32768 \
    --max-output-tokens 256 \
    --result-dir ./results/tog \
    --checkpoint-every 10 \
    --seed 42 \
    --temperature 0 \
    --connect-timeout 5 \
    --max-parse-retries 0 \
    --timeout 15 \
    --max-questions 10