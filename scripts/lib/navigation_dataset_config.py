"""Read and validate a navigation dataset card using only the standard library.

Print metadata and runner arguments as newline-delimited fields for Bash.
Validated configuration values cannot contain line breaks or NUL characters.
"""
import json
import os
from pathlib import Path
import re
import sys

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
DISPLAY = {"hybrid", "title", "id"}
POLICY = {"first", "random", "question-aware"}
SCHEMAS = {"general", "freebase", "wikidata"}
GRAPH_SOURCES = {"kg", "annotations"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value, field, empty=False):
    require(isinstance(value, str) and (empty or bool(value))
            and not any(c in value for c in "\n\r\0"), f"{field}: expected a single-line string")
    return value


def choice(value, field, options):
    value = text(value, field)
    require(value in options, f"{field}: expected one of {', '.join(sorted(options))}")
    return value


def integer(value, field, minimum):
    require(type(value) is int and value >= minimum, f"{field}: expected integer >= {minimum}")


def boolean(value, field):
    require(type(value) is bool, f"{field}: expected boolean")


def object_fields(value, field, expected, optional=()):
    require(isinstance(value, dict), f"{field}: expected an object")
    missing = set(expected) - value.keys()
    extra = value.keys() - set(expected) - set(optional)
    require(not missing, f"{field}: missing field(s): {', '.join(sorted(missing))}")
    require(not extra, f"{field}: unknown field(s): {', '.join(sorted(extra))}")


def load_card(path, dataset):
    with path.open(encoding="utf-8") as stream:
        card = json.load(stream)
    object_fields(card, "card", (
        "schema_version", "name", "kg_schema", "navigation", "default_variant", "variants",
    ), ("description", "pair_graph_qa", "allow_qa_prefix_env_override"))
    require(type(card["schema_version"]) is int and card["schema_version"] == 1,
            "schema_version: expected 1")
    require(card["name"] == dataset and NAME.fullmatch(dataset),
            "name: must match the dataset card's filename and --dataset")
    choice(card["kg_schema"], "kg_schema", SCHEMAS)
    for field in ("pair_graph_qa", "allow_qa_prefix_env_override"):
        boolean(card.get(field, False), field)

    nav = card["navigation"]
    object_fields(nav, "navigation", (
        "hops", "max_navigation_steps", "max_actions", "context_window",
        "entity_id_col", "relation_id_col", "bidirectional",
        "entity_display", "relation_display", "max_actions_policy",
    ), ("demonstration_file",))
    if "demonstration_file" in nav:
        text(nav["demonstration_file"], "navigation.demonstration_file")
    text(nav["hops"], "navigation.hops")
    for field in ("entity_id_col", "relation_id_col"):
        # A null column means the dataset has no corresponding title map.
        if nav[field] is not None:
            text(nav[field], f"navigation.{field}")
    integer(nav["max_navigation_steps"], "navigation.max_navigation_steps", 0)
    if nav["max_actions"] is not None:
        integer(nav["max_actions"], "navigation.max_actions", 1)
    integer(nav["context_window"], "navigation.context_window", 1)
    boolean(nav["bidirectional"], "navigation.bidirectional")
    choice(nav["entity_display"], "navigation.entity_display", DISPLAY)
    choice(nav["relation_display"], "navigation.relation_display", DISPLAY)
    choice(nav["max_actions_policy"], "navigation.max_actions_policy", POLICY)

    variants = card["variants"]
    require(isinstance(variants, dict) and bool(variants), "variants: expected at least one variant")
    default = text(card["default_variant"], "default_variant")
    require(default in variants, "default_variant must exist in variants")
    for name, variant in variants.items():
        require(NAME.fullmatch(name), f"Invalid variant name: {name}")
        field = f"variants.{name}"
        object_fields(variant, field, ("graph_source", "triplets_file", "qa_file_prefix", "result_suffix"))
        choice(variant["graph_source"], f"{field}.graph_source", GRAPH_SOURCES)
        if variant["graph_source"] == "kg":
            text(variant["triplets_file"], f"{field}.triplets_file")
        else:
            require(variant["triplets_file"] is None, f"{field}.triplets_file: must be null for annotations")
        text(variant["qa_file_prefix"], f"{field}.qa_file_prefix", empty=True)
        suffix = text(variant["result_suffix"], f"{field}.result_suffix", empty=True)
        require(not suffix or NAME.fullmatch(suffix), f"{field}.result_suffix: expected one directory name")
    return card


def option_value(args, option):
    """Return the last explicit value, including empty values, or None."""
    found = None
    for index, arg in enumerate(args):
        if arg == option:
            require(index + 1 < len(args) and not args[index + 1].startswith("--"),
                    f"Missing value for {option}")
            found = args[index + 1]
        elif arg.startswith(option + "="):
            found = arg.split("=", 1)[1]
    return found


def select_variant(card, requested, runner_args):
    """Resolve a variant without knowing any dataset names or file conventions."""
    variants = card["variants"]
    if requested:
        require(requested in variants,
                f"Unknown {card['name']} variant: {requested} (use {', '.join(variants)}).")
    triplets = option_value(runner_args, "--triplets-file")
    prefix = option_value(runner_args, "--qa-file-prefix")
    graph = option_value(runner_args, "--graph-source")
    paired = card.get("pair_graph_qa", False)

    def matches(field, value):
        if value is None:
            return set()
        return {name for name, variant in variants.items() if variant[field] == value}

    triplet_variants = matches("triplets_file", triplets)
    qa_variants = matches("qa_file_prefix", prefix) if paired else set()
    graph_variants = matches("graph_source", graph)
    # Annotation-only execution ignores triplet filenames, including a legacy
    # explicit filename supplied alongside an annotation profile.
    if graph == "annotations" and graph_variants:
        triplet_variants = set()

    # For paired variants, never silently mix a custom KG with the default QA
    # (or a custom QA with the default KG). Both explicit overrides are allowed.
    if paired:
        require(triplets is None or triplet_variants or prefix is not None,
                "Custom paired triplets require an explicit --qa-file-prefix.")
        require(prefix is None or qa_variants or triplets is not None,
                "Custom paired QA prefixes require an explicit --triplets-file.")

    candidates = None
    for known in (triplet_variants, qa_variants, graph_variants):
        if known:
            candidates = known if candidates is None else candidates & known
    require(candidates is None or candidates, "Explicit graph and QA options select different variants.")
    if requested:
        require(candidates is None or requested in candidates,
                "DATASET_VARIANT conflicts with explicit graph or QA options.")
        selected = requested
    elif candidates:
        default = card["default_variant"]
        # Shared values such as graph_source=kg may match several variants;
        # prefer the card default if it is among those candidates.
        if default in candidates:
            selected = default
        else:
            require(len(candidates) == 1, "Ambiguous dataset variant; set DATASET_VARIANT explicitly.")
            selected = next(iter(candidates))
    else:
        selected = card["default_variant"]

    variant = variants[selected]
    require(not (variant["graph_source"] == "annotations" and graph == "kg"),
            "The selected annotations variant is incompatible with --graph-source kg.")
    return selected, variant


def card_arguments(card, requested, runner_args, env):
    selected, variant = select_variant(card, requested, runner_args)
    nav = card["navigation"]
    entity_display = choice(env.get("ENTITY_DISPLAY") or nav["entity_display"], "ENTITY_DISPLAY", DISPLAY)
    relation_display = choice(env.get("RELATION_DISPLAY") or nav["relation_display"], "RELATION_DISPLAY", DISPLAY)
    policy = choice(env.get("MAX_ACTIONS_POLICY") or nav["max_actions_policy"], "MAX_ACTIONS_POLICY", POLICY)
    bidirectional = choice(env.get("BIDIRECTIONAL") or str(nav["bidirectional"]).lower(),
                           "BIDIRECTIONAL", {"true", "false"})
    prefix = variant["qa_file_prefix"]
    if card.get("allow_qa_prefix_env_override", False):
        prefix = text(env.get("QA_FILE_PREFIX") or prefix, "QA_FILE_PREFIX", empty=True)

    args = ["--dataset", card["name"], "--hops", nav["hops"]]
    for field, flag in (("entity_id_col", "--entity-id-col"),
                        ("relation_id_col", "--relation-id-col")):
        if nav[field] is not None:
            args.extend((flag, nav[field]))
    args.extend(("--graph-source", variant["graph_source"],
                 "--max-navigation-steps", str(nav["max_navigation_steps"])))
    if nav["max_actions"] is not None:
        args.extend(("--max-actions", str(nav["max_actions"])))
    args.extend(("--context-window", str(nav["context_window"]),
                 "--entity-display", entity_display, "--relation-display", relation_display,
                 "--max-actions-policy", policy))
    if variant["graph_source"] == "kg":
        args.extend(("--triplets-file", variant["triplets_file"]))
    if prefix:
        args.extend(("--qa-file-prefix", prefix))
    if nav.get("demonstration_file"):
        args.extend(("--demonstration-file", nav["demonstration_file"]))
    if bidirectional == "true":
        args.append("--bidirectional")
    return [selected, card["kg_schema"], variant["result_suffix"], *args]


def main():
    path, dataset, requested, *runner_args = sys.argv[1:]
    try:
        card = load_card(Path(path), dataset)
        print("\n".join(card_arguments(card, requested, runner_args, os.environ)))
    except (OSError, ValueError) as exc:
        print(f"Invalid navigation dataset configuration ({path}): {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
