#!/usr/bin/env bash
# Shared card loader and experiment helpers. Dataset values live in JSON cards.
NAV_CONFIG_LIB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAV_DATASET_CARD_DIR="${DATASET_CONFIG_DIR:-$NAV_CONFIG_LIB_DIR/../../configs/datasets}"

# A new card is automatically recognized by filename; no hard-coded registry.
navigation_has_dataset() {
    [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && -f "$NAV_DATASET_CARD_DIR/$1.json" ]]
}

# Populate NAV_DATASET_ARGS, NAV_VARIANT, NAV_KG_SCHEMA, and NAV_RESULT_SUFFIX.
# Keep the JSON loader separate from PYTHON_BIN (which may wrap model inference).
navigation_dataset_defaults() {
    local dataset="$1" variant="${2:-}" payload
    local -a fields=()
    shift 2
    if ! navigation_has_dataset "$dataset"; then
        echo "No navigation dataset card for: $dataset" >&2
        return 2
    fi
    payload=$("${DATASET_CONFIG_PYTHON:-python3}" "$NAV_CONFIG_LIB_DIR/navigation_dataset_config.py" \
        "$NAV_DATASET_CARD_DIR/$dataset.json" "$dataset" "$variant" "$@") || return $?
    mapfile -t fields <<< "$payload"
    NAV_VARIANT="${fields[0]}"
    NAV_KG_SCHEMA="${fields[1]}"
    NAV_RESULT_SUFFIX="${fields[2]}"
    NAV_DATASET_ARGS=("${fields[@]:3}")
}

# Find an explicit runner option (supports both --flag value and --flag=value).
navigation_has_option() {
    local option="$1" arg
    shift
    for arg in "$@"; do
        [[ "$arg" == "$option" || "$arg" == "$option="* ]] && return 0
    done
    return 1
}

navigation_option_value() {
    local option="$1" value='' found=false
    shift
    while (( $# )); do
        case "$1" in
            "$option")
                if (( $# < 2 )) || [[ "$2" == --* ]]; then
                    echo "Missing value for $option" >&2
                    return 2
                fi
                value="$2"; found=true; shift
                ;;
            "$option="*) value="${1#*=}"; found=true ;;
        esac
        shift
    done
    [[ "$found" == true ]] || return 1
    printf '%s\n' "$value"
}

# Merge card defaults into a low-level runner command without duplicating
# explicit options. The card loader resolves graph/QA variant choices.
navigation_apply_defaults() {
    local dataset="$1" variant="${2:-}"
    shift 2
    local graph_override='' option value i
    if navigation_has_option --graph-source "$@"; then
        graph_override=$(navigation_option_value --graph-source "$@") || return $?
    fi
    navigation_dataset_defaults "$dataset" "$variant" "$@" || return $?
    NAV_RUNNER_ARGS=("$@")
    for ((i=0; i<${#NAV_DATASET_ARGS[@]}; i++)); do
        option="${NAV_DATASET_ARGS[i]}"
        if [[ "$option" == --bidirectional ]]; then
            if ! navigation_has_option "$option" "$@"; then
                NAV_RUNNER_ARGS+=("$option")
            fi
            continue
        fi
        value="${NAV_DATASET_ARGS[++i]}"
        if [[ "$option" == --triplets-file && "$graph_override" == annotations ]]; then
            continue
        fi
        if ! navigation_has_option "$option" "$@"; then
            NAV_RUNNER_ARGS+=("$option" "$value")
        fi
    done
}

# Print the exact options selected for the upcoming run. When an option is
# omitted, label it as a runner default rather than duplicating Python defaults.
navigation_summary_option() {
    local label="$1" option="$2" fallback="$3" value
    shift 3
    if navigation_has_option "$option" "$@"; then
        value=$(navigation_option_value "$option" "$@") || return $?
    else
        value="$fallback"
    fi
    printf '%-23s %s\n' "$label:" "$value"
}

navigation_print_run_summary() {
    local variant="$1" graph_source structured=false direction=outgoing prompting shots
    shift
    graph_source=$(navigation_option_value --graph-source "$@" || printf 'kg')
    prompting=$(navigation_option_value --prompting-approach "$@" || printf 'zero-shot')
    shots=$(navigation_option_value --n-shots "$@" || printf '0')
    # The runner promotes one-shot with an omitted/zero shot count to one.
    if [[ "$prompting" == one-shot && "$shots" == 0 ]]; then shots=1; fi
    if navigation_has_option --bidirectional "$@"; then direction=bidirectional; fi
    if navigation_has_option --structured-output "$@"; then structured=true; fi

    printf '\n============================================================\n'
    navigation_summary_option "Dataset" --dataset "runner default" "$@"
    printf '%-23s %s\n' "Variant:" "${variant:-runner/custom}"
    navigation_summary_option "Split" --split-label "runner default" "$@"
    navigation_summary_option "Graph source" --graph-source "kg (runner default)" "$@"
    if [[ "$graph_source" == annotations ]]; then
        printf '%-23s %s\n' "Triplets:" "not loaded (annotation graph)"
    else
        navigation_summary_option "Triplets" --triplets-file "triplets.txt (runner default)" "$@"
    fi
    navigation_summary_option "QA prefix" --qa-file-prefix "none" "$@"
    navigation_summary_option "Hops" --hops "runner default" "$@"
    printf '%-23s %s\n' "Direction:" "$direction"
    navigation_summary_option "Entity ID column" --entity-id-col "not supplied (optional map)" "$@"
    navigation_summary_option "Relation ID column" --relation-id-col "not supplied (optional map)" "$@"
    navigation_summary_option "Entity display" --entity-display "runner default" "$@"
    navigation_summary_option "Relation display" --relation-display "runner default" "$@"
    navigation_summary_option "Model profile" --model-config "runner default" "$@"
    navigation_summary_option "Prompt directory" --prompt-dir "repository prompts (runner default)" "$@"
    navigation_summary_option "Prompting" --prompting-approach "zero-shot (runner default)" "$@"
    printf '%-23s %s\n' "Shots:" "$shots"
    if [[ "$shots" != 0 ]]; then
        navigation_summary_option "Demo history" --demo-history-mode "runner default" "$@"
        navigation_summary_option "Demo max actions" --demo-max-actions "runner default" "$@"
    fi
    navigation_summary_option "Navigation" --navigation-approach "runner default" "$@"
    navigation_summary_option "Memory" --memory-approach "runner default" "$@"
    printf '%-23s %s\n' "Structured:" "$structured"
    navigation_summary_option "Max steps" --max-navigation-steps "runner default" "$@"
    navigation_summary_option "Max actions" --max-actions "uncapped (runner default)" "$@"
    navigation_summary_option "Action policy" --max-actions-policy "runner default" "$@"
    navigation_summary_option "Context window" --context-window "runner default" "$@"
    navigation_summary_option "Temperature" --temperature "runner default" "$@"
    navigation_summary_option "Seed" --seed "runner default" "$@"
    navigation_summary_option "Timeout (s)" --timeout "runner default" "$@"
    navigation_summary_option "Timeout cooldown (s)" --timeout-cooldown "runner default" "$@"
    navigation_summary_option "Parse retries" --max-parse-retries "runner default" "$@"
    if navigation_has_option --question-idxs "$@"; then
        printf '%-23s %s\n' "Question subset:" "explicit question indices"
    else
        navigation_summary_option "Max questions" --max-questions "all" "$@"
    fi
    navigation_summary_option "Result directory" --result-dir "runner default" "$@"
    printf '============================================================\n\n'
}

# Common controlled-test runner. The batch scripts choose models and modes.
navigation_run() {
    local dataset="$1" variant="$2" model_config="$3" prompting="$4"
    local root="${RESULT_ROOT:-./results/navigation}" result_dir
    local -a prompt_flags=() debug_flags=() runner_args=()
    navigation_dataset_defaults "$dataset" "$variant" || return $?
    result_dir="$root"
    if [[ -n "$NAV_RESULT_SUFFIX" ]]; then
        result_dir="${root%/}/$NAV_RESULT_SUFFIX"
    fi

    case "$prompting" in
        zero-shot) prompt_flags=(--prompting-approach zero-shot --n-shots 0) ;;
        one-shot) prompt_flags=(--prompting-approach one-shot --n-shots 1
                              --demo-history-mode full --demo-max-actions 5) ;;
        *) echo "Unknown prompting mode: $prompting" >&2; return 2 ;;
    esac
    if [[ -n "${MAX_QUESTIONS:-}" ]]; then debug_flags+=(--max-questions "$MAX_QUESTIONS"); fi
    if [[ "${SHOW_NAVIGATION:-false}" == true ]]; then debug_flags+=(--show-navigation); fi
    if [[ "${DEBUG:-false}" == true ]]; then debug_flags+=(--debug); fi

    runner_args=(
        "${NAV_DATASET_ARGS[@]}"
        --model-config "$model_config"
        --split-label "${SPLIT_LABEL:-test}"
        --prompt-dir "${PROMPT_DIR:-./prompts}"
        --navigation-approach tuple --memory-approach full
        --result-dir "$result_dir"
        "${prompt_flags[@]}" "${debug_flags[@]}"
        --structured-output --temperature 0 --seed 42
        --timeout 15 --timeout-cooldown 0 --max-parse-retries 0
    )
    navigation_print_run_summary "$NAV_VARIANT" "${runner_args[@]}"
    "${PYTHON_BIN:-python}" ./kgqa_navigation.py "${runner_args[@]}"
}
