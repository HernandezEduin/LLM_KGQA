# Navigation dataset cards

Each JSON card defines the **dataset-specific** defaults consumed by the
navigation batch launchers and development prompt sweep. Model profiles,
prompting modes, and other experiment settings remain independent. The direct
Python runner's CLI defaults are unchanged.

## Cards

- [Kinship](kinship.json)
- [MQuAKE-ST Single](mquake_single.json)
- [MQuAKE-ST Multi](mquake_multi.json)
- [MetaQA](metaqa.json)
- [PathQuestion (PQ)](pq.json)
- [PathQuestion-Large (PQL)](pql.json)
- [CWQ-Composition](cwq_composition.json)
- [Copyable template](_template.json)

## Add a dataset

1. Copy the template:

   ```bash
   cp configs/datasets/_template.json configs/datasets/my_dataset.json
   ```

2. Set `name` to `my_dataset` (the filename stem and the name of the local
   `data/my_dataset/` directory), and edit the navigation settings, KG schema,
   and graph/QA variants. The template is deliberately not a recognized dataset.
3. Run from the repository root:

   ```bash
   DATASETS=my_dataset MODEL_CONFIG=configs/models/qwen3.json \
   bash scripts/kgqa_navigation_runs.sh
   ```

   Or run a development prompt sweep:

   ```bash
   DATASETS=my_dataset MODEL_CONFIG=configs/models/qwen3.json \
   bash scripts/kgqa_navigation_prompt_sweep.sh
   ```

   The shorthand defaults to one-shot structured evaluation; explicit runner
   flags remain supported. No registry or shell-code change is needed.

## Card fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Card schema version; currently 1. |
| `name` | Dataset name, matching the JSON filename stem and runner dataset argument. |
| `description` | Optional human-readable description. |
| `kg_schema` | `general`, `freebase`, or `wikidata`; used only when opting in to `KG_SCHEMA=auto`. |
| `navigation` | Hop selection, maximum steps/actions, context window, ID-column names, traversal direction, display modes, and action-cap policy. |
| `default_variant` | Name of a variant listed under `variants`. |
| `pair_graph_qa` | When true, the graph and QA variant are selected together. Custom graph/QA overrides must be supplied as a pair. |
| `allow_qa_prefix_env_override` | When true, a nonempty `QA_FILE_PREFIX` can override the selected variant's QA prefix. |
| `variants` | Graph source, triplet filename, QA filename prefix, and result-directory suffix for each named variant. |

The navigation field `max_actions` may be set to `null` to omit the action
cap. When an optional title mapping file is absent, set its corresponding
`entity_id_col` or `relation_id_col` to JSON `null` and use `id` display if
raw IDs are already human-readable (as in Kinship). The reader omits that
ID-column CLI option; the runner handles missing mapping files. Set `bidirectional` to true only when backward traversal is intended.
Use `hybrid`, `title`, or `id` for display fields, and `first`, `random`, or
`question-aware` for the action-cap policy.

A variant's `graph_source` is either `kg` or `annotations`. Use a triplet
filename for `kg` or `null` for `annotations`. An empty `qa_file_prefix`
means `qa_<hops>hop.csv`; a nonempty prefix is prepended to that filename.
An empty `result_suffix` uses the default result root; choose distinct
suffixes for different KG/QA variants.

PQ/PQL keep Filtered as the default and Source as an alternative. CWQ retains
Original, Seeds, and Annotations variants, with Original as the default.

## Loading and overrides

The shared shell launcher in
[`scripts/lib/navigation_defaults.sh`](../../scripts/lib/navigation_defaults.sh)
uses a standard-library-only Python JSON reader to validate the selected card
before invoking the model runner. It reads values as data, not executable code.

- `DATASET_VARIANT` selects a variant. Batch scripts also accept a
  space-separated `DATASET_VARIANTS` list.
- Explicit sweep CLI arguments take precedence over the card. Existing
  display, directionality, and action-policy environment overrides still work.
- `DATASET_CONFIG_DIR` optionally selects an alternate directory containing
  the cards; the repository's `configs/datasets/` is used otherwise.
- The reader uses `python3` by default; set `DATASET_CONFIG_PYTHON` if a
  different Python executable is needed. `PYTHON_BIN` continues to select
  the experiment runner independently.

See [dataset documentation](../../docs/datasets.md) for the default settings,
launcher examples, and graph/QA file layout.
