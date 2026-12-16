#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Each invocation is one controlled experiment.
# Supply dataset-specific runner arguments after the script name.
# The sweep owns --split-label, --prompt-dir and --result-dir.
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

# Explicit schema selection avoids inferring provenance from dataset names.
# general: original + ten general candidates; schema families add three each.
case "${KG_SCHEMA:-general}" in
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
        echo "Unknown KG_SCHEMA: ${KG_SCHEMA}. Use general, freebase, wikidata, or all." >&2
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
        "$@" \
        --split-label dev \
        --prompt-dir "$prompt_dir" \
        --result-dir "$result_root"
done
