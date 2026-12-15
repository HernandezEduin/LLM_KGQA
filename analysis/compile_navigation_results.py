"""
Compile KGQA navigation results into a compact CSV.

Example:
    python analysis/compile_navigation_results.py --dataset kinship

Output:
    results/navigation/compiled/kinship.csv

Each run contributes:
    - one Overall row
    - one row per available hop

The output keeps the main paper metrics together with a compact set of
trajectory and efficiency diagnostics that are useful for analysis.
"""

import argparse
import csv
import json
from pathlib import Path


PATH_METRICS = [
    "PED",
    "RTED",
    "RED",
    "F1_SG",
    "F1_REL",
]

# PATH_DIAGNOSTICS = [
#     "path_exact_match",
#     "relation_chain_exact_match",
#     "relation_prefix_recall",
#     "triplet_prefix_recall",
#     "predicted_path_length",
#     "reference_path_length",
# ]

EFFICIENCY_METRICS = [
    "actual_llm_calls",
    "logical_decisions",
    "executed_graph_edges",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "total_seconds",
]

ERROR_METRICS = [
    "unknown",
    "timeouts",
    "errors",
    "max_actions_exceeded",
    "max_actions_truncated",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compile navigation experiment results."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name, e.g. kinship or mquake_multi.",
    )

    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("./results/navigation"),
        help="Navigation results root directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path.",
    )

    parser.add_argument(
        "--split-label",
        choices=["test", "dev", "validation"],
        default="test",
        help="Compile only this evaluation split (legacy results are test).",
    )

    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="Include runs created with --max-questions.",
    )

    parser.add_argument(
        "--include-annotation",
        action="store_true",
        help="Include gold-annotation sanity checks (excluded by default).",
    )
    return parser.parse_args()


def load_result(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def model_name(config):
    """
    Produce the same readable model name used by the runner.
    """
    return config.get("model_profile_name", config["model"])


def output_format(config):
    return (
        "structured"
        if config.get("structured_output")
        else "unstructured"
    )


def termination_value(section_stats, reason):
    termination_reasons = section_stats.get("termination_reasons", {})

    if not isinstance(termination_reasons, dict):
        return None

    return termination_reasons.get(reason, 0)


def graph_source(config):
    """Normalize legacy labels when compiling old and new experiment results."""
    source = config.get("graph_source", "kg")
    return {"full": "kg", "annotation": "annotations"}.get(source, source)


def make_row(
    config,
    section_name,
    section_stats,
    source_file,
):
    path_stats = section_stats.get("path_fidelity", {})
    answer_stats = section_stats.get("final_entity", {})

    accuracy = answer_stats.get("Hits1")

    # Fallback in case Hits1 is unavailable.
    if accuracy is None:
        total = section_stats.get("running_count", 0)
        correct = section_stats.get("accuracy", 0)

        accuracy = (
            correct / total
            if total
            else 0.0
        )

    row = {
        "Model": model_name(config),
        "Prompting": config.get(
            "prompting_approach",
            config.get("requested_prompting_approach"),
        ),
        "Format": output_format(config),
        "GraphSource": graph_source(config),
        "SplitLabel": config.get("split_label", "test"),
        "EntityDisplay": config.get("entity_display", "legacy"),
        "RelationDisplay": config.get("relation_display", "legacy"),
        "PromptStyle": Path(config["prompt_dir"]).name if config.get("prompt_dir") else "legacy",
        "PromptFingerprint": config.get("prompt_fingerprint", "legacy"),
        "Hop": section_name,
        "N": section_stats.get("running_count"),
        "Correct": answer_stats.get(
            "correct",
            section_stats.get("accuracy"),
        ),
        "Accuracy": 100 * accuracy,
    }

    # Main paper path-fidelity metrics.
    for metric in PATH_METRICS:
        row[metric] = path_stats.get(metric)
        for suffix in ("answer_correct", "answer_incorrect"):
            key = f"{metric}_{suffix}"
            row[key] = path_stats.get(key)
            row[f"{key}_support"] = path_stats.get(f"{key}_support")
    for suffix in ("answer_correct", "answer_incorrect"):
        row[f"path_count_{suffix}"] = path_stats.get(f"count_{suffix}")

    for metric in ("answer_within_path", "answer_passed", "answer_one_hop_away", "premature_stop"):
        row[metric] = answer_stats.get(metric)
        row[f"{metric}_count"] = answer_stats.get(f"{metric}_count")
        row[f"{metric}_support"] = answer_stats.get(f"{metric}_support")

    # Per-question means already produced by avg_dict() in the runner.
    for metric in EFFICIENCY_METRICS:
        row[metric] = section_stats.get(metric)

    # Error / interface diagnostics.
    for metric in ERROR_METRICS:
        row[metric] = section_stats.get(metric)

    # Compact termination summary.
    row["termination_llm_stop"] = termination_value(
        section_stats,
        "llm_stop",
    )
    row["termination_max_steps"] = termination_value(
        section_stats,
        "max_steps",
    )

    row["Source"] = source_file.name

    return row


def hop_sort_key(section):
    """
    Overall first, then numeric hops.
    """
    if section == "overall":
        return -1

    try:
        return int(section)
    except ValueError:
        return 999


def compile_file(path, dataset):
    try:
        payload = load_result(path)
    except (json.JSONDecodeError, OSError):
        print(f"[WARN] Skipping unreadable file: {path}")
        return []

    config = payload.get("config", {})
    statistics = payload.get("statistics", {})

    if config.get("dataset") != dataset:
        return []

    rows = []

    for section in sorted(
        statistics.keys(),
        key=hop_sort_key,
    ):
        section_stats = statistics[section]

        if not isinstance(section_stats, dict):
            continue

        label = (
            "Overall"
            if section == "overall"
            else str(section)
        )

        rows.append(
            make_row(
                config=config,
                section_name=label,
                section_stats=section_stats,
                source_file=path,
            )
        )

    return rows


def find_result_files(dataset_dir: Path):
    """
    Find experiment result JSON files.

    Excludes:
        - JSON files directly in the dataset root
        - anything inside a directory named 'test'
    """
    result_files = []

    for path in dataset_dir.rglob("*.json"):
        relative = path.relative_to(dataset_dir)

        # Ignore files directly under:
        # results/navigation/<dataset>/
        if len(relative.parts) == 1:
            continue

        # Ignore any test directory.
        directory_parts = relative.parts[:-1]
        if any(part.lower() == "test" for part in directory_parts):
            continue

        result_files.append(path)

    return sorted(result_files)


def main():
    args = parse_args()

    dataset_dir = args.results_root / args.dataset

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Result directory not found: {dataset_dir}"
        )

    result_files = find_result_files(dataset_dir)

    rows = []

    for path in result_files:
        try:
            payload = load_result(path)
        except (json.JSONDecodeError, OSError):
            print(f"[WARN] Skipping {path}")
            continue

        config = payload.get("config", {})

        if config.get("dataset") != args.dataset:
            continue

        if config.get("split_label", "test") != args.split_label:
            continue

        if not args.include_annotation and graph_source(config) == "annotations":
            continue

        # Skip sample/debug runs by default.
        if (
            not args.include_partial
            and config.get("max_questions") is not None
        ):
            continue

        statistics = payload.get("statistics", {})

        for section in sorted(
            statistics.keys(),
            key=hop_sort_key,
        ):
            section_stats = statistics[section]

            if not isinstance(section_stats, dict):
                continue

            label = (
                "Overall"
                if section == "overall"
                else str(section)
            )

            rows.append(
                make_row(
                    config=config,
                    section_name=label,
                    section_stats=section_stats,
                    source_file=path,
                )
            )

    if not rows:
        raise RuntimeError(
            f"No matching results found for {args.dataset}"
        )

    #
    # Sort:
    #   prompting
    #   model
    #   overall -> hop2 -> hop3 -> ...
    #
    def row_sort_key(row):
        hop = row["Hop"]

        if hop == "Overall":
            hop_value = -1
        else:
            try:
                hop_value = int(hop)
            except ValueError:
                hop_value = 999

        return (
            row["Prompting"],
            row["Model"],
            row["Format"],
            hop_value,
        )

    rows.sort(key=row_sort_key)

    output = args.output

    if output is None:
        output = (
            args.results_root
            / "compiled"
            / (f"{args.dataset}.csv" if args.split_label == "test"
               else f"{args.dataset}_{args.split_label}.csv")
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = [
        "Model",
        "Prompting",
        "Format",
        "GraphSource",
        "SplitLabel",
        "EntityDisplay",
        "RelationDisplay",
        "PromptStyle",
        "PromptFingerprint",
        "Hop",
        "N",
        "Correct",
        "Accuracy",
        "PED",
        "RTED",
        "RED",
        "F1_SG",
        "F1_REL",
        *[
            key
            for metric in PATH_METRICS
            for suffix in ("answer_correct", "answer_incorrect")
            for key in (f"{metric}_{suffix}", f"{metric}_{suffix}_support")
        ],
        "path_count_answer_correct",
        "path_count_answer_incorrect",
        "answer_within_path",
        "answer_within_path_count",
        "answer_within_path_support",
        "answer_passed",
        "answer_passed_count",
        "answer_passed_support",
        "answer_one_hop_away",
        "answer_one_hop_away_count",
        "answer_one_hop_away_support",
        "premature_stop",
        "premature_stop_count",
        "premature_stop_support",
        "actual_llm_calls",
        "logical_decisions",
        "executed_graph_edges",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "total_seconds",
        "termination_llm_stop",
        "termination_max_steps",
        "unknown",
        "timeouts",
        "errors",
        "max_actions_exceeded",
        "max_actions_truncated",
        "Source",
    ]

    with output.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset: {args.dataset}")
    print(f"Runs found: {len(result_files)}")
    print(f"Rows written: {len(rows)}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
