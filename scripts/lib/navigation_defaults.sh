#!/usr/bin/env bash
# Shared dataset profiles and experiment helpers. Source from navigation scripts.
# Dataset settings live here; model selection and prompting modes live in callers.

# Keep the supported profile list here so launchers need no dataset-specific
# branching when a new profile is added.
navigation_has_dataset() {
    case "$1" in
        kinship|mquake_single|mquake_multi|metaqa|pq|pql|cwq_composition) return 0 ;;
        *) return 1 ;;
    esac
}

# Populate NAV_DATASET_ARGS, NAV_VARIANT, NAV_KG_SCHEMA, and NAV_RESULT_SUFFIX.
navigation_dataset_defaults() {
    local dataset="$1"
    local variant="${2:-}"
    local hops=n max_steps=3 max_actions=200 context_window=32768
    local entity_id_col=QID relation_id_col=Property
    local triplets_file=triplets.txt qa_prefix='' graph_source=kg
    local bidirectional=false entity_display=hybrid relation_display=hybrid
    NAV_KG_SCHEMA=general
    NAV_RESULT_SUFFIX=''

    case "$dataset" in
        kinship)
            max_actions=100
            context_window=8192
            ;;
        mquake_single|mquake_multi)
            max_steps=4
            NAV_KG_SCHEMA=wikidata
            ;;
        metaqa)
            entity_id_col=EID
            relation_id_col=RID
            ;;
        pq|pql)
            entity_id_col=EID
            relation_id_col=RID
            NAV_KG_SCHEMA=freebase
            variant="${variant:-filtered}"
            case "$variant" in
                filtered|source)
                    triplets_file="${variant}_triplets.txt"
                    qa_prefix="$variant"
                    NAV_RESULT_SUFFIX="$variant"
                    ;;
                *)
                    echo "Unknown $dataset variant: $variant (use filtered or source)." >&2
                    return 2
                    ;;
            esac
            ;;
        cwq_composition)
            max_steps=5
            entity_id_col=MID
            relation_id_col=RID
            relation_display=id
            bidirectional=true
            NAV_KG_SCHEMA=freebase
            # Local runs use qa_nhop.csv; set QA_FILE_PREFIX=cwq for cwq_qa_nhop.csv.
            qa_prefix="${QA_FILE_PREFIX:-}"
            variant="${variant:-original}"
            case "$variant" in
                original) ;;
                seeds)
                    triplets_file=seeds.txt
                    NAV_RESULT_SUFFIX=seeds
                    ;;
                annotations)
                    graph_source=annotations
                    NAV_RESULT_SUFFIX=annotations
                    ;;
                *)
                    echo "Unknown CWQ variant: $variant (use original, seeds, or annotations)." >&2
                    return 2
                    ;;
            esac
            ;;
        *)
            echo "No navigation dataset defaults for: $dataset" >&2
            return 2
            ;;
    esac

    variant="${variant:-original}"
    case "$dataset:$variant" in
        kinship:original|mquake_single:original|mquake_multi:original|metaqa:original|pq:*|pql:*|cwq_composition:*) ;;
        *) echo "Unknown $dataset variant: $variant (use original)." >&2; return 2 ;;
    esac

    NAV_VARIANT="$variant"
    NAV_DATASET_ARGS=(
        --dataset "$dataset"
        --hops "$hops"
        --entity-id-col "$entity_id_col"
        --relation-id-col "$relation_id_col"
        --graph-source "$graph_source"
        --max-navigation-steps "$max_steps"
        --max-actions "$max_actions"
        --context-window "$context_window"
        --entity-display "${ENTITY_DISPLAY:-$entity_display}"
        --relation-display "${RELATION_DISPLAY:-$relation_display}"
        --max-actions-policy "${MAX_ACTIONS_POLICY:-first}"
    )
    if [[ "$graph_source" == kg ]]; then
        NAV_DATASET_ARGS+=(--triplets-file "$triplets_file")
    fi
    if [[ -n "$qa_prefix" ]]; then
        NAV_DATASET_ARGS+=(--qa-file-prefix "$qa_prefix")
    fi
    case "${BIDIRECTIONAL:-$bidirectional}" in
        true) NAV_DATASET_ARGS+=(--bidirectional) ;;
        false) ;;
        *) echo "BIDIRECTIONAL must be true or false." >&2; return 2 ;;
    esac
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

# Merge profile defaults into a low-level runner command without duplicating
# explicit options. For PQ/PQL, keep the KG and QA variant paired.
navigation_apply_defaults() {
    local dataset="$1" variant="${2:-}"
    shift 2
    local triplets='' prefix='' graph_override='' candidate='' option value i
    local explicit_triplets=false explicit_prefix=false
    if navigation_has_option --triplets-file "$@"; then
        triplets=$(navigation_option_value --triplets-file "$@") || return $?
        explicit_triplets=true
    fi
    if navigation_has_option --qa-file-prefix "$@"; then
        prefix=$(navigation_option_value --qa-file-prefix "$@") || return $?
        explicit_prefix=true
    fi
    if navigation_has_option --graph-source "$@"; then
        graph_override=$(navigation_option_value --graph-source "$@") || return $?
    fi
    case "$dataset" in
        pq|pql)
            case "$triplets" in
                filtered_triplets.txt) candidate=filtered ;;
                source_triplets.txt) candidate=source ;;
                '') ;;
                *) if [[ "$explicit_prefix" == false ]]; then
                    echo "Custom PQ/PQL triplets require an explicit --qa-file-prefix." >&2; return 2
                fi ;;
            esac
            case "$prefix" in
                filtered|source)
                    if [[ -n "$candidate" && "$candidate" != "$prefix" ]]; then
                        echo "PQ/PQL triplets and QA prefix select different variants." >&2; return 2
                    fi
                    candidate="$prefix" ;;
                '') if [[ "$explicit_prefix" == true && "$explicit_triplets" == false ]]; then
                    echo "Custom PQ/PQL QA prefixes require an explicit --triplets-file." >&2; return 2
                fi ;;
                *) if [[ "$explicit_triplets" == false ]]; then
                    echo "Custom PQ/PQL QA prefixes require an explicit --triplets-file." >&2; return 2
                fi ;;
            esac
            if [[ -n "$variant" && -n "$candidate" && "$variant" != "$candidate" ]]; then
                echo "DATASET_VARIANT conflicts with explicit PQ/PQL graph or QA options." >&2
                return 2
            fi
            variant="${variant:-$candidate}"
            ;;
        cwq_composition)
            if [[ "$graph_override" == annotations ]]; then
                candidate=annotations
            elif [[ "$triplets" == seeds.txt ]]; then
                candidate=seeds
            elif [[ "$triplets" == triplets.txt ]]; then
                candidate=original
            fi
            if [[ -n "$variant" && -n "$candidate" && "$variant" != "$candidate" ]]; then
                echo "DATASET_VARIANT conflicts with explicit CWQ graph options." >&2
                return 2
            fi
            variant="${variant:-$candidate}"
            if [[ "$variant" == annotations && "$graph_override" == kg ]]; then
                echo "The CWQ annotations variant is incompatible with --graph-source kg." >&2
                return 2
            fi
            ;;
    esac

    navigation_dataset_defaults "$dataset" "$variant" || return $?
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

# Common controlled-test runner. The batch scripts choose models and modes.
navigation_run() {
    local dataset="$1" variant="$2" model_config="$3" prompting="$4"
    local root="${RESULT_ROOT:-./results/navigation}" result_dir
    local -a prompt_flags=() debug_flags=()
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

    printf '\n=== %s / %s / %s / %s ===\n' "$dataset" "$NAV_VARIANT" "$model_config" "$prompting"
    "${PYTHON_BIN:-python}" ./kgqa_navigation.py \
        "${NAV_DATASET_ARGS[@]}" \
        --model-config "$model_config" \
        --split-label "${SPLIT_LABEL:-test}" \
        --prompt-dir "${PROMPT_DIR:-./prompts}" \
        --navigation-approach tuple --memory-approach full \
        --result-dir "$result_dir" \
        "${prompt_flags[@]}" "${debug_flags[@]}" \
        --structured-output --temperature 0 --seed 42 \
        --timeout 15 --timeout-cooldown 0 --max-parse-retries 0
}
