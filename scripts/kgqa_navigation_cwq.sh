#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"

datasets=(cwq_composition)
# Keep the existing model matrix; override with MODEL_CONFIG if desired.
model_configs=(
    "configs/models/qwen3.5.json"
    "configs/models/qwen3.json"
    "configs/models/gemma4.json"
    "configs/models/ministral-3-instruct-q4.json"
)
if [[ -n "${MODEL_CONFIG:-}" ]]; then model_configs=("$MODEL_CONFIG"); fi
read -r -a variants <<< "${DATASET_VARIANTS:-${DATASET_VARIANT:-original}}"
read -r -a prompting_modes <<< "${PROMPTING_MODES:-zero-shot one-shot}"

for prompting in "${prompting_modes[@]}"; do
    for dataset in "${datasets[@]}"; do
        for variant in "${variants[@]}"; do
            for model_config in "${model_configs[@]}"; do
                navigation_run "$dataset" "$variant" "$model_config" "$prompting"
            done
        done
    done
done
