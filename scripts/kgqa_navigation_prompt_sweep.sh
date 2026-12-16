#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. The full runner CLI remains supported.
# DATASETS/MODEL_CONFIG enable the controlled-experiment shorthand.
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

# Preserve the existing explicit runner-argument interface. In shorthand mode,
# require both dataset and model selection instead of silently using Python's defaults.
if [[ -z "${DATASETS:-}${MODEL_CONFIG:-}${PROMPTING_MODES:-}${DATASET_VARIANTS:-}" ]]; then
    if (( $# == 0 )); then
        echo "Select a dataset and model: DATASETS=kinship MODEL_CONFIG=configs/models/qwen3.json bash $0" >&2
        exit 2
    fi
    run_sweep "${DATASET_VARIANT:-}" false "$@"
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
if navigation_has_option --model-config "$@"; then
    model="$(navigation_option_value --model-config "$@")"
else
    model="${MODEL_CONFIG:-}"
fi
if [[ -z "$model" ]]; then
    echo "Set MODEL_CONFIG or pass --model-config for the prompt sweep." >&2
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
            run_controlled_sweep "$dataset" "$model" "$prompting" "$variant" "$force_variant_suffix" "$@"
        done
    done
done
