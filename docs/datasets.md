# Datasets

## Local Layout

Datasets are expected under:

```text
data/<dataset_name>/
```

A standard dataset contains:

```text
triplets.txt
qa_<hops>hop.csv
```

For example:

```text
qa_nhop.csv
```

Encoded datasets such as MQuAKE may additionally contain:

```text
node_data.csv
relation_data.csv
```

These mapping files are optional. When they are absent, as in unencoded datasets such as Kinship, entity and relation strings are treated as already human-readable and title mappings are omitted from prompts.

The `data/` directory is a local dataset location and is not part of the checked-in repository tree.

## Datasets Used in the Paper

The paper evaluates the navigation-ready **KINSHIP** and **MQuAKE-ST** resources, including the Single Answer and Multi Answer MQuAKE-ST settings.

Dataset releases, preparation details, and associated THESEUS resources are maintained in the [THESEUS repository](https://github.com/HalcyonSolutions/THESEUS).

For paper reproduction, use the dataset versions distributed through THESEUS rather than reconstructing them from the generic layout description above.

## Dataset Names Used by the Runners

The paper experiment scripts use:

- `kinship`
- `mquake_single`
- `mquake_multi`

See [Reproducibility](reproducibility.md) for the experiment scripts and configured hop/action/context limits.

## Shared navigation dataset defaults

Individual JSON dataset cards live in [`configs/datasets/`](../configs/datasets/README.md).
Each dataset has its own card. The batch launchers and development prompt sweep
read those cards using
[`scripts/lib/navigation_defaults.sh`](../scripts/lib/navigation_defaults.sh).
Copy [`_template.json`](../configs/datasets/_template.json) to add a new
dataset without editing the launcher. The Python runner's standalone CLI
defaults are unchanged.

All profiles use `--hops n`, the `first` action-cap policy, and the shared
KG by default. Entity display is hybrid except for Kinship, which uses raw
entity and relation IDs.

| Dataset | Default graph | QA prefix | ID columns | Traversal | Max steps | Max actions | Context | Relation display | KG schema |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `kinship` | `triplets.txt` | none | none / none | outgoing | 3 | 100 | 8192 | id | general |
| `mquake_single` | `triplets.txt` | none | QID / Property | outgoing | 4 | 200 | 32768 | hybrid | Wikidata |
| `mquake_multi` | `triplets.txt` | none | QID / Property | outgoing | 4 | 200 | 32768 | hybrid | Wikidata |
| `metaqa` | `triplets.txt` | none | EID / RID | outgoing | 3 | 200 | 32768 | hybrid | general |
| `pq` | `filtered_triplets.txt` | filtered | EID / RID | outgoing | 3 | 200 | 32768 | hybrid | Freebase |
| `pql` | `filtered_triplets.txt` | filtered | EID / RID | outgoing | 3 | 200 | 32768 | hybrid | Freebase |
| `cwq_composition` | `triplets.txt` | none | MID / RID | bidirectional | 5 | 200 | 32768 | id | Freebase |

Kinship has neither `node_data.csv` nor `relation_data.csv`. Its card uses
JSON `null` for both ID-column fields and `id` for both display fields. The
card reader omits null ID-column flags; the runner already supports absent
optional title-map files.

The MetaQA title-column defaults assume EID/RID mapping files when provided;
they have not been verified against a local MetaQA installation. CWQ uses
`qa_nhop.csv` by default, matching the current local launcher. For the released
`cwq_qa_nhop.csv`, set `QA_FILE_PREFIX=cwq`.

### Graph variants

- PQ/PQL: `filtered` (default) pairs `filtered_triplets.txt` with
  `filtered_qa_nhop.csv`; `source` pairs `source_triplets.txt` with
  `source_qa_nhop.csv`. Set `DATASET_VARIANT=source` to select Source.
- CWQ: `original` (default) uses `triplets.txt`; `seeds` uses
  `seeds.txt`; `annotations` builds a question-specific annotation graph
  without loading a triplet file. All three use the same QA prefix and
  bidirectional traversal by default.

### Batch launchers

Run from the repository root:

```bash
# PQ and PQL, filtered only, one-shot
MODEL_CONFIG=configs/models/qwen3.5.json bash scripts/kgqa_navigation_pq.sh

# Opt in to Source, or run both variants
DATASET_VARIANT=source bash scripts/kgqa_navigation_pq.sh
DATASET_VARIANTS="filtered source" bash scripts/kgqa_navigation_pq.sh

# CWQ original, seeds, or annotations (zero-shot and one-shot)
MODEL_CONFIG=configs/models/qwen3.5.json bash scripts/kgqa_navigation_cwq.sh
DATASET_VARIANT=seeds MODEL_CONFIG=configs/models/qwen3.5.json bash scripts/kgqa_navigation_cwq.sh
DATASET_VARIANT=annotations MODEL_CONFIG=configs/models/qwen3.5.json bash scripts/kgqa_navigation_cwq.sh

# Select a subset of the datasets from the general launcher
DATASETS="kinship mquake_single" MODEL_CONFIG=configs/models/qwen3.5.json bash scripts/kgqa_navigation_runs.sh
```

The Qwen3.5 examples assume the local profile already exists; the repository
does not ship it. Without a model override, the general and PQ/PQL launchers
retain their committed model lists; the CWQ launcher uses the committed Qwen3
profile. The general launcher still defaults to Kinship and both MQuAKE
variants. PQ/PQL run one-shot by default, while the general and CWQ launchers
run zero-shot and one-shot. `PROMPTING_MODES="one-shot"` selects only one mode.

Common batch overrides: `SPLIT_LABEL` (default test), `MODEL_CONFIG`,
`PROMPT_DIR`, `ENTITY_DISPLAY`, `RELATION_DISPLAY`, `BIDIRECTIONAL` (true/false),
`MAX_ACTIONS_POLICY`, `MAX_QUESTIONS`, `SHOW_NAVIGATION`, `DEBUG`, and
`PYTHON_BIN`. The default batch result root is `./results/navigation`;
Source/Filtered, seeds, and annotations use distinct subdirectories. Set
`RESULT_ROOT` to change the base directory.

Before each run the shared launcher prints the resolved experiment summary
from the actual runner arguments, including the selected graph/QA variant,
model, prompting and resource limits, prompt directory, and output directory.

The direct Python runner remains available for arbitrary overrides outside
these presets. The development prompt sweep also accepts `DATASETS`,
`MODEL_CONFIG`, `PROMPTING_MODES`, and variant selection using the same
cards, with one-shot structured evaluation as its shorthand default.
See [prompt sweep documentation](../prompts/README.md) for examples.
