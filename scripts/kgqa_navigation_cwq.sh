#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"

# Qwen3 is committed. Select a local Qwen3.5 profile explicitly via MODEL_CONFIG.
model_configs=("${MODEL_CONFIG:-configs/models/qwen3.json}")
datasets=(cwq_composition)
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
