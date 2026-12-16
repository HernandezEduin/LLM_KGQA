#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Each invocation is one controlled experiment.
# Known datasets use shared defaults; explicit runner arguments take precedence.
# The sweep owns no model or prompting settings.
# The sweep owns --split-label, --prompt-dir and --result-dir.
source "$(dirname "${BASH_SOURCE[0]}")/lib/navigation_defaults.sh"
result_root="${RESULT_ROOT:-./results/navigation/prompt_sweep}"
python_bin="${PYTHON_BIN:-python}"
for arg in "$@"; do
    case "$arg" in
        --split-label|--split-label=*|--prompt-dir|--prompt-dir=*|--result-dir|--result-dir=*)
            echo "The sweep controls $arg; use RESULT_ROOT to select an output directory." >&2
            exit 2
            ;;
    esac
done

# Reuse profile defaults for supported datasets; custom datasets still accept
# the legacy full runner command without modification.
runner_args=("$@")
kg_schema="${KG_SCHEMA:-general}"
if navigation_has_option --dataset "$@"; then
    dataset=$(navigation_option_value --dataset "$@")
    if navigation_has_dataset "$dataset"; then
        navigation_apply_defaults "$dataset" "${DATASET_VARIANT:-}" "$@"
        runner_args=("${NAV_RUNNER_ARGS[@]}")
        if [[ -z "${RESULT_ROOT:-}" && -n "$NAV_RESULT_SUFFIX" ]]; then
            result_root="${result_root%/}/$NAV_RESULT_SUFFIX"
        fi
        if [[ "$kg_schema" == auto ]]; then kg_schema="$NAV_KG_SCHEMA"; fi
    elif [[ -n "${DATASET_VARIANT:-}" ]]; then
        echo "DATASET_VARIANT is supported only for configured datasets." >&2
        exit 2
    fi
fi

styles=(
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

# General remains the default; KG_SCHEMA=auto opts into the configured provenance.
# general: original + ten general candidates; schema families add three each.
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
        exit 2
        ;;
esac

for style in "${styles[@]}"; do
    prompt_dir="./prompts"
    if [[ "$style" != "default" ]]; then
        prompt_dir="./prompts/variants/$style"
    fi
    printf '\n=== Development prompt style: %s ===\n' "$style"
    "$python_bin" ./kgqa_navigation.py \
        "${runner_args[@]}" \
        --split-label dev \
        --prompt-dir "$prompt_dir" \
        --result-dir "$result_root"
done
