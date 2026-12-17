#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"

# Same experiment matrix as the PQ/PQL tuple launcher.
model_configs=(
    "configs/models/qwen3.json"
    "configs/models/gemma4.json"
    "configs/models/ministral-3-instruct-q4.json"
)
if [[ -n "${MODEL_CONFIG:-}" ]]; then model_configs=("$MODEL_CONFIG"); fi
read -r -a datasets <<< "${DATASETS:-pq pql}"
read -r -a variants <<< "${DATASET_VARIANTS:-${DATASET_VARIANT:-filtered source}}"
read -r -a prompting_modes <<< "${PROMPTING_MODES:-zero-shot one-shot}"

run_relation_first() {
    local dataset="$1" variant="$2" model_config="$3" prompting="$4"
    local navigation_approach="factorized"
    local root="${RESULT_ROOT:-./results/navigation}" result_dir
    local -a prompt_flags=() debug_flags=() runner_args=()

    # Read the existing dataset card, including the selected graph/QA variant.
    navigation_dataset_defaults "$dataset" "$variant" || return $?

    # Preserve the legacy relation-first output layout.
    result_dir="${root%/}"
    if [[ -n "$NAV_RESULT_SUFFIX" ]]; then
        result_dir="$result_dir/$NAV_RESULT_SUFFIX"
    fi
    result_dir="$result_dir/$navigation_approach"

    case "$prompting" in
        zero-shot)
            prompt_flags=(--prompting-approach zero-shot --n-shots 0)
            ;;
        one-shot)
            prompt_flags=(--prompting-approach one-shot --n-shots 1
                          --demo-history-mode full --demo-max-actions 5)
            ;;
        *)
            echo "Unknown prompting mode: $prompting" >&2
            return 2
            ;;
    esac

    if [[ -n "${MAX_QUESTIONS:-}" ]]; then debug_flags+=(--max-questions "$MAX_QUESTIONS"); fi
    if [[ "${SHOW_NAVIGATION:-false}" == true ]]; then debug_flags+=(--show-navigation); fi
    if [[ "${DEBUG:-false}" == true ]]; then debug_flags+=(--debug); fi

    runner_args=(
        "${NAV_DATASET_ARGS[@]}"
        --model-config "$model_config"
        --split-label "${SPLIT_LABEL:-test}"
        --prompt-dir "${PROMPT_DIR:-./prompts}"
        --navigation-approach "$navigation_approach" --memory-approach full
        --result-dir "$result_dir"
        "${prompt_flags[@]}" "${debug_flags[@]}"
        --structured-output --temperature 0 --seed 42
        --timeout 15 --timeout-cooldown 0 --max-parse-retries 0
    )

    navigation_print_run_summary "$NAV_VARIANT" "${runner_args[@]}"
    "${PYTHON_BIN:-python}" ./kgqa_navigation.py "${runner_args[@]}"
}

for prompting in "${prompting_modes[@]}"; do
    for dataset in "${datasets[@]}"; do
        for variant in "${variants[@]}"; do
            for model_config in "${model_configs[@]}"; do
                run_relation_first "$dataset" "$variant" "$model_config" "$prompting"
            done
        done
    done
done
