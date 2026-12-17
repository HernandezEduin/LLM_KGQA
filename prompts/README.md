# Navigation prompt styles

The default tuple and relation-stage templates are loaded from this directory.
To experiment with another style, copy both templates into a new directory and
pass --prompt-dir PATH. Each template uses Python string.Template placeholders
($name or ${name}); JSON braces are literal. Use $$ for a literal dollar sign.
Keep all existing placeholders, although their order and surrounding prose can
change. Missing/unknown placeholders fail at startup. Keep the JSON action/stop
and relation/stop contracts consistent with the controller. Demonstration hop
formatting, parse-correction prompts, and other workflows are not templated.
Template hashes are stored in result metadata and the combined fingerprint is
part of the result filename.

## Development prompt candidates

The original templates in this directory are the unchanged baseline. Thirteen schema-independent
alternatives are provided in `variants/`. Each changes instruction wording
only: the state/action layout, placeholder interface, response JSON examples,
demonstration rendering, and controller semantics are held fixed.

| Style | Hypothesis |
| --- | --- |
| `prompts/` | Original baseline |
| `variants/01_concise` | Concise: Use the question to choose the next useful action. Stop only when the current entity or selected destination satisfies the whole question. |
| `variants/02_stop_first` | Stop-first: Before selecting an action, check whether the current entity already answers the entire question. If it does, stop without moving. Otherwise evaluate the destination of the best legal action: if it answers the entire question, move and stop; if it resolves only part of the question, move and continue. Do not take another step merely because more actions exist. |
| `variants/03_constraint_completion` | Constraint completion: Identify the requested entity and every condition or modifier in the question. Determine which conditions the evidence already establishes and which remain unresolved. Choose an action that addresses an unresolved condition. A candidate satisfying only some conditions is intermediate; stop when the evidence supports the full question, not merely the most salient phrase. |
| `variants/04_relation_composition` | Relation composition: Read the question as a possible composition of relationships starting from the named source. Infer the next relationship from the wording and the available evidence, then choose the listed action that best realizes it. Relation labels need not repeat the exact words of the question. Do not assume a fixed number of hops; stop once the composition resolves the requested entity. |
| `variants/05_candidate_comparison` | Candidate comparison: Compare the legal actions before choosing. Consider the relation meaning, its direction, the destination and how the move advances the entire question. Prefer the candidate whose evidence best supports the next required step over a merely familiar or lexically similar candidate. If the current entity already answers the question, do not move. |
| `variants/06_direction_aware` | Direction-aware: Interpret each triple as an assertion from its canonical head through its relation to its canonical tail. Where a traversal direction and destination are provided, follow that actual destination even for a backward traversal. Interpret the relationship in the correct orientation relative to the current entity. Do not confuse the relation's canonical tail with the destination of a backward action. |
| `variants/07_evidence_grounded` | Evidence-grounded: Use only graph evidence available in this observation. Distinguish what the evidence establishes from what you know independently about an entity. Do not assume an unshown edge exists, or treat a familiar entity as an answer without support. When evidence is incomplete, take the legal action that most directly advances the question; do not claim completion merely from plausibility. |
| `variants/08_answer_type` | Answer type: Infer the kind of entity or value requested by the question, such as a person, place, organization, object, event or other value, without imposing a fixed set of types. Use this as a guide rather than proof. Prefer a move that advances toward the requested answer while resolving the remaining relationships; stop only when both the requested role and the full question are satisfied. |
| `variants/09_schema_aware` | Schema-aware: Treat labels and identifiers according to their role, not their spelling. A Wikidata Q/P identifier, Freebase MID or dotted predicate, or a dataset-specific identifier may denote an entity or relation. Use readable titles and meaningful predicate segments when present; opaque IDs alone do not establish meaning. Intermediate connector or compound-value nodes may be necessary steps and are not automatically the requested answer. Do not assume one particular KG schema. |
| `variants/10_recovery_aware` | Recovery-aware: Use the current entity and any visible history to assess progress. Prefer actions that resolve a remaining part of the question instead of repeating an unproductive move. Revisiting an entity can be useful to recover from a wrong branch, so do not forbid it categorically. If the current entity or a selected destination answers the whole question, stop rather than exploring further. |
| `variants/17_concise_stop_first` | Concise + stop-first: mandatory current-entity and destination answer checks before further exploration. |
| `variants/18_concise_schema` | Concise + schema-aware: semantic relation selection using labels or structured predicates without assuming a particular KG. |
| `variants/19_concise_recovery` | Concise + recovery-aware + stop-first: recover from wrong branches without continuing beyond a supported answer. |

The thirteen general styles are intended for Freebase, Wikidata, and other KGs. They do not
require a particular ID scheme or inject dataset names, gold paths, answers,
or hop counts. The schema-aware candidate explicitly addresses mixed identifier
and relation-label conventions. The direction-aware candidate distinguishes
canonical assertion direction from actual traversal direction. No candidate
requires history to be present or changes the JSON schema.

Use `--prompt-dir ./prompts/variants/02_stop_first` for an individual
candidate. Compare styles on the development split with the same model,
graph variant, display modes, memory, demonstrations, seed, and action/step
limits. Use the KG selected for the intended evaluation to choose the prompt;
annotation-only experiments are useful diagnostics, not a replacement for KG
evaluation. Reserve the test split for the selected frozen configuration.

### Run a controlled development sweep

From the repository root, pass the same arguments you would supply to the
navigation runner, excluding `--split-label`, `--prompt-dir`, and
`--result-dir` (the sweep sets these). For example, for CWQ-Composition:

```bash
RESULT_ROOT=./results/navigation/prompt_sweep/cwq_original \
bash scripts/kgqa_navigation_prompt_sweep.sh \
    --dataset cwq_composition --hops n \
    --entity-id-col MID --relation-id-col RID \
    --graph-source kg --triplets-file triplets.txt --bidirectional \
    --model-config configs/models/qwen3.json \
    --entity-display hybrid --relation-display hybrid \
    --navigation-approach tuple --memory-approach full \
    --prompting-approach one-shot --n-shots 1 \
    --demo-history-mode full --demo-max-actions 5 \
    --max-navigation-steps 5 --max-actions 200 \
    --max-actions-policy first --context-window 32768 \
    --structured-output --temperature 0 --seed 42 --timeout 15
```

The sweep also accepts the batch launcher's environment-variable interface:

```bash
DATASETS=kinship \
bash scripts/kgqa_navigation_prompt_sweep.sh
```

In this shorthand, the selected dataset card supplies the dataset arguments,
and the experiment defaults to one-shot prompting with one full-history
demonstration (maximum five demo actions), tuple navigation, full memory,
structured output, seed 42, temperature 0, timeout 15 seconds, zero cooldown,
and no parse retries. The split is always dev. The general family of 14
prompts remains the default; set `KG_SCHEMA=auto` to choose per dataset.
The default model matrix is Qwen3.5, Gemma-4, and Ministral-3 Instruct Q4. The corresponding local model profiles must exist. Use `MODEL_CONFIG` for a single model, `MODEL_CONFIGS` for a space-separated custom matrix, or an explicit `--model-config` (highest priority).

`DATASETS="kinship mquake_single"` sweeps several datasets;
`PROMPTING_MODES="zero-shot one-shot"` evaluates both modes separately.
`DATASET_VARIANT` selects a graph variant, or use `DATASET_VARIANTS="filtered source"`
for multiple PQ/PQL variants. Multiple variant sweeps append the card's
result suffix to the result root, even when `RESULT_ROOT` is explicitly set.
The shorthand also accepts `MAX_QUESTIONS`, `SHOW_NAVIGATION`, and `DEBUG`.
Explicit runner arguments (such as `--dataset`, `--model-config`, and
`--prompting-approach`) override the shorthand values. A dataset selection is required for shorthand; models default to the explicit three-profile matrix.
Each prompt run prints a resolved configuration summary before inference,
including the actual prompt directory, model, and dataset settings.

The sweep now sources the [shared dataset profiles](../docs/datasets.md).
The full command above still works; explicit runner arguments take precedence.
For known datasets, omitted dataset flags are filled from the profile. For
example, the same CWQ one-shot sweep can be written as:

```bash
KG_SCHEMA=auto RESULT_ROOT=./results/navigation/prompt_sweep/cwq_original \
bash scripts/kgqa_navigation_prompt_sweep.sh \
    --dataset cwq_composition --model-config configs/models/qwen3.5.json \
    --navigation-approach tuple --memory-approach full \
    --prompting-approach one-shot --n-shots 1 \
    --demo-history-mode full --demo-max-actions 5 \
    --structured-output --temperature 0 --seed 42 --timeout 15 \
    --max-parse-retries 0
```

The Qwen3.5 example assumes an existing local model profile. If necessary,
supply `--qa-file-prefix cwq` or `QA_FILE_PREFIX=cwq`. For PQ/PQL, the
default uses the Filtered graph and QA. Select Source with
`DATASET_VARIANT=source`; use `DATASET_VARIANT=seeds` or
`DATASET_VARIANT=annotations` for CWQ variants. With no explicit
`RESULT_ROOT`, variant runs use distinct variant subdirectories. Set an
explicit `RESULT_ROOT` for experiments differing in other settings not
uniquely represented in runner filenames. Custom datasets retain the full
runner-command interface.
Run zero-shot separately if desired. A small pilot can use
`--max-questions 5`; do not select the final prompt on that pilot alone.

```bash
python analysis/compile_navigation_results.py \
    --dataset cwq_composition --split-label dev \
    --results-root ./results/navigation/prompt_sweep/cwq_original
```

The CSV includes PromptStyle (the default directory is named prompts),
PromptFingerprint, accuracy, path fidelity, navigation behavior and token metrics.
Use `--include-partial` for pilots and `--include-annotation` for
annotation-only diagnostics. Prefer terminal accuracy on a fixed development
set as the primary selection criterion; use RTED/PED and navigation behavior metrics
as secondary diagnostics, comparing token cost as well. Compare candidate styles within each fixed model and graph/prompting configuration. To select a shared dataset-level prompt, average the same metric across a fixed, equally weighted model matrix; do not pool different graph variants, splits or prompting regimes.

## KG-specific development candidates

Six additional styles are available (three per schema). Use the matching
family when the dataset's KG provenance is known. The baseline and all general styles remain available. The specialized styles use the same
controller interface, JSON examples and state layout.

| Style | Intended KG | Hypothesis |
| --- | --- | --- |
| `variants/11_freebase_predicates` | Freebase | Predicate semantics |
| `variants/12_freebase_cvt` | Freebase | Compound-value nodes |
| `variants/13_freebase_inverse_composition` | Freebase | Inverse composition |
| `variants/14_wikidata_properties` | Wikidata | Property semantics |
| `variants/15_wikidata_semantic_vs_metadata` | Wikidata | Semantic versus metadata |
| `variants/16_wikidata_statement_context` | Wikidata | Statement context |

Freebase candidates distinguish dotted predicates, shortened relation labels,
compound-value/mediator nodes, and inverse traversal. Wikidata candidates
distinguish item/property semantics, question-relevant metadata, and
statement/qualifier context. These instructions do not assume that a derived
graph preserves every feature of the original KG. They do not provide gold
paths, required hop counts, or extra observations. Identifier examples are
schema guidance rather than additional action options.

For CWQ-Composition, Freebase is the appropriate family; for MQuAKE-ST,
Wikidata is the appropriate family. Use Freebase variants for PQ/PQL where
the graph is Freebase-derived, including versions with shortened relation
labels. For independent or synthetic KGs, keep the general candidates.

### Select the schema family in a sweep

Set the environment variable `KG_SCHEMA` before invoking
`scripts/kgqa_navigation_prompt_sweep.sh`:

| KG_SCHEMA | Candidates |
| --- | --- |
| `general` (default) | 14: baseline + thirteen general |
| `freebase` | 17: general set + three Freebase |
| `wikidata` | 17: general set + three Wikidata |
| `all` | 20: all candidates |
| `auto` | Selected profile schema (14 general or 17 schema-specific candidates) |

For example, prefix the CWQ command above with `KG_SCHEMA=freebase` and
the MQuAKE-ST command with `KG_SCHEMA=wikidata`. Alternatively, opt in to
`KG_SCHEMA=auto` to use the schema explicitly stored in the dataset profile;
without it, the general family remains the default. All evaluations still use
the dev split. Use the same evaluation settings for general and specialized
candidates. To run one specialized prompt independently, pass its directory
to the runner, e.g. `--prompt-dir ./prompts/variants/12_freebase_cvt`.


To evaluate only the new development candidates with the default model matrix:

```bash
DATASETS=kinship \
PROMPT_STYLES="17_concise_stop_first 18_concise_schema 19_concise_recovery" \
bash scripts/kgqa_navigation_prompt_sweep.sh
```

`PROMPT_STYLES` optionally selects a space-separated subset of styles in the active `KG_SCHEMA` family. These three follow-up candidates are inspired by the Kinship dev sweep; they are not yet evaluated. Keep the test split untouched until a prompt has been selected.
