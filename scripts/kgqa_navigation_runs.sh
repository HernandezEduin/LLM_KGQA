#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"

# Preserve the committed paper model list; select a local profile using MODEL_CONFIG.
model_configs=(
    "configs/models/qwen3.json"
    "configs/models/gemma4.json"
    "configs/models/qwen2.5-instruct-q4.json"
    "configs/models/llama3.1-instruct-q4.json"
    "configs/models/granite3.3.json"
    "configs/models/ministral-3-instruct-q4.json"
    "configs/models/olmo-3-instruct.json"
    "configs/models/phi4-mini.json"
)
if [[ -n "${MODEL_CONFIG:-}" ]]; then model_configs=("$MODEL_CONFIG"); fi
read -r -a datasets <<< "${DATASETS:-kinship mquake_single mquake_multi}"
variants=("")
if [[ -n "${DATASET_VARIANTS:-${DATASET_VARIANT:-}}" ]]; then
    read -r -a variants <<< "${DATASET_VARIANTS:-${DATASET_VARIANT:-}}"
fi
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
