#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. The full runner CLI remains supported.
# DATASETS/MODEL_CONFIG/MODEL_CONFIGS enable the controlled-experiment shorthand.
# The sweep owns --split-label, --prompt-dir and --result-dir.
source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"
python_bin="${PYTHON_BIN:-python}"
for arg in "$@"; do
    case "$arg" in
        --split-label|--split-label=*|--prompt-dir|--prompt-dir=*|--result-dir|--result-dir=*)
            echo "The sweep controls $arg; use RESULT_ROOT to select an output directory." >&2
            exit 2
            ;;
    esac
done

run_sweep() {
    local variant="$1" force_variant_suffix="$2"
    shift 2
    local result_root="${RESULT_ROOT:-./results/navigation/prompt_sweep}"
    local kg_schema="${KG_SCHEMA:-general}"
    local dataset style prompt_dir resolved_variant=""
    local -a command_args=() runner_args=("$@") styles=(
        default
        01_concise
        02_stop_first
        03_constraint_completion
        04_relation_composition
        05_candidate_comparison
        06_direction_aware
        07_evidence_grounded
        08_answer_type
        09_schema_aware
        10_recovery_aware
        17_concise_stop_first
        18_concise_schema
        19_concise_recovery
    )

    # Reuse card defaults; custom datasets still accept the full runner command.
    if navigation_has_option --dataset "$@"; then
        dataset=$(navigation_option_value --dataset "$@")
        if navigation_has_dataset "$dataset"; then
            navigation_apply_defaults "$dataset" "$variant" "$@"
            runner_args=("${NAV_RUNNER_ARGS[@]}")
            resolved_variant="$NAV_VARIANT"
            if [[ ( -z "${RESULT_ROOT:-}" || "$force_variant_suffix" == true ) && -n "$NAV_RESULT_SUFFIX" ]]; then
                result_root="${result_root%/}/$NAV_RESULT_SUFFIX"
            fi
            if [[ "$kg_schema" == auto ]]; then kg_schema="$NAV_KG_SCHEMA"; fi
        elif [[ -n "$variant" ]]; then
            echo "Dataset variants are supported only for configured datasets." >&2
            return 2
        fi
    fi

    # General remains the default; KG_SCHEMA=auto uses card provenance.
    case "$kg_schema" in
        general) ;;
        freebase)
            styles+=(11_freebase_predicates 12_freebase_cvt 13_freebase_inverse_composition)
            ;;
        wikidata)
            styles+=(14_wikidata_properties 15_wikidata_semantic_vs_metadata 16_wikidata_statement_context)
            ;;
        all)
            styles+=(11_freebase_predicates 12_freebase_cvt 13_freebase_inverse_composition
                     14_wikidata_properties 15_wikidata_semantic_vs_metadata 16_wikidata_statement_context)
            ;;
        *)
            echo "Unknown KG_SCHEMA: $kg_schema. Use general, freebase, wikidata, all, or auto for configured datasets." >&2
            return 2
            ;;
    esac

    # Optionally evaluate only selected candidates within the active family.
    if [[ -n "${PROMPT_STYLES:-}" ]]; then
        local available_style found
        local -a requested_styles=()
        read -r -a requested_styles <<< "$PROMPT_STYLES"
        if (( ${#requested_styles[@]} == 0 )); then
            echo "PROMPT_STYLES must contain at least one style." >&2
            return 2
        fi
        for style in "${requested_styles[@]}"; do
            found=false
            for available_style in "${styles[@]}"; do
                if [[ "$style" == "$available_style" ]]; then found=true; break; fi
            done
            if [[ "$found" == false ]]; then
                echo "Unknown prompt style for KG_SCHEMA=$kg_schema: $style" >&2
                return 2
            fi
        done
        styles=("${requested_styles[@]}")
    fi

    for style in "${styles[@]}"; do
        prompt_dir="./prompts"
        if [[ "$style" != "default" ]]; then
            prompt_dir="./prompts/variants/$style"
        fi
        printf '\n=== Development prompt style: %s ===\n' "$style"
        command_args=(
            "${runner_args[@]}"
            --split-label dev
            --prompt-dir "$prompt_dir"
            --result-dir "$result_root"
        )
        navigation_print_run_summary "$resolved_variant" "${command_args[@]}"
        "$python_bin" ./kgqa_navigation.py "${command_args[@]}"
    done
}

# The shorthand uses the same controlled settings as the batch launchers.
# Explicit options are applied first and never duplicated.
run_controlled_sweep() {
    local dataset="$1" model="$2" prompting="$3" variant="$4" force_variant_suffix="$5"
    shift 5
    local option value i
    local -a args=("$@") defaults=(
        --dataset "$dataset" --model-config "$model"
        --prompting-approach "$prompting"
        --navigation-approach tuple --memory-approach full
        --temperature 0 --seed 42 --timeout 15 --timeout-cooldown 0
        --max-parse-retries 0 --structured-output
    )
    case "$prompting" in
        zero-shot) defaults+=(--n-shots 0) ;;
        one-shot) defaults+=(--n-shots 1 --demo-history-mode full --demo-max-actions 5) ;;
        *) echo "Unknown prompting mode: $prompting (use zero-shot or one-shot)." >&2; return 2 ;;
    esac
    if [[ -n "${MAX_QUESTIONS:-}" ]]; then defaults+=(--max-questions "$MAX_QUESTIONS"); fi
    if [[ "${SHOW_NAVIGATION:-false}" == true ]]; then defaults+=(--show-navigation); fi
    if [[ "${DEBUG:-false}" == true ]]; then defaults+=(--debug); fi

    for ((i=0; i<${#defaults[@]}; i++)); do
        option="${defaults[i]}"
        case "$option" in
            --structured-output|--show-navigation|--debug)
                if ! navigation_has_option "$option" "${args[@]}"; then args+=("$option"); fi
                ;;
            *)
                value="${defaults[++i]}"
                if ! navigation_has_option "$option" "${args[@]}"; then args+=("$option" "$value"); fi
                ;;
        esac
    done

    printf '\n=== %s / %s / %s / %s (dev) ===\n' "$dataset" "$model" "$prompting" "${variant:-default variant}"
    run_sweep "$variant" "$force_variant_suffix" "${args[@]}"
}

# Default model matrix for development prompt selection. Explicit CLI takes
# precedence over MODEL_CONFIG (one model), then MODEL_CONFIGS (space-separated).
model_configs=(
    "configs/models/qwen3.5.json"
    "configs/models/gemma4.json"
    "configs/models/ministral-3-instruct-q4.json"
)
if navigation_has_option --model-config "$@"; then
    model_configs=("$(navigation_option_value --model-config "$@")")
elif [[ -n "${MODEL_CONFIG:-}" ]]; then
    model_configs=("$MODEL_CONFIG")
elif [[ -n "${MODEL_CONFIGS:-}" ]]; then
    read -r -a model_configs <<< "$MODEL_CONFIGS"
fi
if (( ${#model_configs[@]} == 0 )) || [[ -z "${model_configs[0]}" ]]; then
    echo "Select a non-empty model configuration." >&2
    exit 2
fi

# Preserve the explicit runner-argument interface and its settings. If no
# model is specified, run the same command for each default model profile.
if [[ -z "${DATASETS:-}${MODEL_CONFIG:-}${MODEL_CONFIGS:-}${PROMPTING_MODES:-}${DATASET_VARIANTS:-}" ]]; then
    if (( $# == 0 )); then
        echo "Select a dataset: DATASETS=kinship bash $0 (or pass --dataset)." >&2
        exit 2
    fi
    for model in "${model_configs[@]}"; do
        if navigation_has_option --model-config "$@"; then
            run_sweep "${DATASET_VARIANT:-}" false "$@"
        else
            run_sweep "${DATASET_VARIANT:-}" false "$@" --model-config "$model"
        fi
    done
    exit
fi

datasets=()
if navigation_has_option --dataset "$@"; then
    datasets=("$(navigation_option_value --dataset "$@")")
else
    read -r -a datasets <<< "${DATASETS:-}"
fi
if (( ${#datasets[@]} == 0 )) || [[ -z "${datasets[0]}" ]]; then
    echo "Set DATASETS or pass --dataset for the prompt sweep." >&2
    exit 2
fi

if navigation_has_option --prompting-approach "$@"; then
    prompting_modes=("$(navigation_option_value --prompting-approach "$@")")
else
    read -r -a prompting_modes <<< "${PROMPTING_MODES:-one-shot}"
fi
if (( ${#prompting_modes[@]} == 0 )); then
    echo "PROMPTING_MODES must contain at least one mode." >&2
    exit 2
fi
variants=("")
if [[ -n "${DATASET_VARIANTS:-${DATASET_VARIANT:-}}" ]]; then
    read -r -a variants <<< "${DATASET_VARIANTS:-${DATASET_VARIANT:-}}"
fi
if (( ${#variants[@]} == 0 )); then
    echo "DATASET_VARIANTS must contain at least one variant." >&2
    exit 2
fi
force_variant_suffix=false
if (( ${#variants[@]} > 1 )); then force_variant_suffix=true; fi

# Validate environment-selected dataset cards and prompting modes before launching.
for dataset in "${datasets[@]}"; do
    if ! navigation_has_option --dataset "$@" && ! navigation_has_dataset "$dataset"; then
        echo "No navigation dataset card for: $dataset (use the full CLI for custom datasets)." >&2
        exit 2
    fi
done
for prompting in "${prompting_modes[@]}"; do
    case "$prompting" in
        zero-shot|one-shot) ;;
        *) echo "Unknown prompting mode: $prompting (use zero-shot or one-shot)." >&2; exit 2 ;;
    esac
done

for dataset in "${datasets[@]}"; do
    for variant in "${variants[@]}"; do
        for prompting in "${prompting_modes[@]}"; do
            for model in "${model_configs[@]}"; do
                run_controlled_sweep "$dataset" "$model" "$prompting" "$variant" "$force_variant_suffix" "$@"
            done
        done
    done
done
