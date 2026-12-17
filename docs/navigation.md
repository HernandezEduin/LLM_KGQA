# Iterative Navigation QA

The iterative navigation workflow treats the language model as a question-conditioned graph-action policy. At each hop, the environment exposes legal outgoing actions from the current entity, the model selects an action, and the controller validates and executes only edges that exist in the local knowledge graph.

The main entry point is `kgqa_navigation.py`. Model identity and deployment metadata are supplied through a validated JSON profile under `configs/models/`; `--model-id` can override only the server-specific API identifier.

## Basic Usage

```bash
python ./kgqa_navigation.py \
  --dataset mquake_single \
  --hops n \
  --model-config configs/models/qwen3.json \
  --navigation-approach tuple \
  --memory-approach full \
  --prompting-approach zero-shot \
  --n-shots 0 \
  --demo-history-mode full \
  --demo-max-actions 10 \
  --max-navigation-steps 4 \
  --max-actions 200 \
  --result-dir ./results
```

## Navigation Approaches

- `tuple`: the model selects directly from complete outgoing edge actions.
- `factorized`: the model selects a relation first, then receives the standard action prompt restricted to edges using that relation.
- `hybrid`: tuple mode is used for smaller neighborhoods, while larger neighborhoods use the same two-stage factorized flow.

## Demonstration Prompting

`--n-shots` prepends complete solved training trajectories to the action-selection prompts. Demonstration sampling is seed-reproducible and prefers longer training trajectories so that later hops contain meaningful gold path history.

One shot corresponds to one complete trajectory. The question and start entity are shown once, after which every hop includes the current entity, the selected history view, the available actions, and the gold JSON action.

`--n-shots 0` preserves zero-shot behavior. `--prompting-approach one-shot` is a convenience alias for `--n-shots 1` when no explicit shot count is supplied.

### Demonstration History

`--demo-history-mode` controls demonstration history independently from test-time navigation memory:

- `full`: show all previous gold hops.
- `last`: show only the immediately previous hop.
- `random`: show one seeded random previous hop.

Hops without a previous edge show `(none)`.

### Demonstration Action Cap

`--demo-max-actions` limits the legal actions displayed in each demonstrated hop. The demonstrated action list always retains the gold next edge; the remaining slots are filled from the sorted neighborhood. The gold `{"action": ...}` ID is recomputed after truncation.

This setting is independent of `--max-actions` and does not modify test-time navigation behavior.

## Test-Time Action Limits

`--max-actions` limits the options shown in each inference prompt. Supported policies include:

- `first` (default): retain the first actions from the deterministic sorted neighborhood.
- `random`: seeded action sampling.
- `question-aware`: deterministic lexical ranking based on the question.

Results retain both prompt-local action IDs and the original sorted graph-action IDs so truncated prompts can be audited.

## Context Window Handling

Prompts are checked against `--context-window` before each model call. If the complete prompt, including demonstrations, exceeds the configured context window, the episode terminates with `context_window_exceeded` before the LLM is called.

## Debugging

Use `--show-navigation` or `--show-actions` to print prompts, model responses, validated actions, and termination reasons while an episode is running.

## Evaluation Notes

- The graph controller executes only legal KG edges listed in the prompt.
- The terminal graph entity is used as the navigation prediction.
- No answer-type hints are inserted into the prompts.
- `first` and `question-aware` are deterministic.
- `random` is reproducible for the same seed, question, step, stage, and current entity.

For the exact paper experiment settings, see [Reproducibility](reproducibility.md).

## Bidirectional navigation

Use `--bidirectional` to expose both incoming and outgoing edges as legal actions. The default remains outgoing-only. Each action is the original KG triplet `(head, relation, tail)`; incoming actions move to the head, not a synthetic inverse edge. Paths remain ordered lists of canonical triplets, and PED, RED, F1_SG, and F1_REL retain their original definitions. Relation-first navigation groups by the original relation ID and displays the available forward/backward counts before destination selection.

CWQ-style QA files can use `Path` (a list of canonical paths), `Rel-Key` (a relation sequence), and optional `Direction` (a sequence of `->`/`<-` traversal markers). Explicit reference paths take precedence over reconstruction. Direction annotations are used for reference reconstruction only, not exposed to the model at inference. For the supplied CWQ Composition data use `--qa-file-prefix cwq --hops n --bidirectional --max-navigation-steps 5` with the appropriate dataset directory and ID column names. Bidirectional result filenames contain `_bidirectional` and the configuration records graph directionality.

## Prompt display, annotation sanity checks, and prompt styles

- `--entity-display {hybrid,title,id}` and `--relation-display {hybrid,title,id}` independently control presentation in tuple actions, relation selection, history, and demonstrations. The default hybrid shows `Title (ID)` only if the mapping differs; title mode falls back to the ID when unavailable. Raw KG IDs, readable result fields, metrics, and question-aware ranking are unchanged.
- `--graph-source annotations` builds a fresh graph for each evaluation question from the union of its released explicit `Multi-Paths`, `Paths`, or `Path` annotation (in that order). The selected KG triplet file is not loaded. `--graph-source kg` (default) uses the file selected by `--triplets-file`, whether it is a source, filtered, or other KG. Missing explicit paths or non-executable/answer-inconsistent paths fail clearly; relation-only annotations are not reconstructed. In one-shot mode each training demonstration uses its own training-row graph, never the test annotation. Canonical triplets and the chosen directionality are preserved.
- Annotation-only runs are oracle-graph diagnostics, not full-KG benchmarks. A correct terminal answer can arise from automatic termination at a dead end or the step budget rather than an explicit model stop. The episode fields `explicit_stop_at_answer` and `automatic_termination_at_answer` distinguish those cases. Graph-expanded references are not reconstructed in annotation mode.
- `--prompt-dir PATH` loads the two navigation-stage templates from a custom directory (see [prompts README](../prompts/README.md)). The default is the repository's `prompts/`. Controller schemas, action indexing, and demonstration formatting remain in Python. Prompt history now follows the chosen entity/relation modes consistently.
- Result filenames include display modes, prompt fingerprint, and an `_annotations` suffix when applicable. The result compiler excludes annotation runs unless `--include-annotation` is set.

Example annotation sanity check: add `--graph-source annotations --entity-display title --relation-display title --max-questions 5 --show-navigation` to your normal navigation command. Use `--bidirectional` for datasets with backward reference steps.

## Evaluation split

Use `--split-label test` (default), `--split-label dev` for hyperparameter tuning, or `--split-label validation` if that is the literal label in the dataset. Selection is exact; missing/empty splits raise an error. Few-shot demonstrations continue to come from train only. Non-test result filenames carry a split suffix; all new results record the split label. The CSV compiler defaults to test and accepts the same split argument, writing a separate CSV for non-test splits.

The earlier graph-source values `full` and `annotation` have been replaced by `kg` and `annotations`. Update CLI invocations accordingly. Existing result JSON files retain their original values; the compiler normalizes those legacy labels and still excludes annotation runs by default.

## Navigation behavior metrics

The controller replays canonical triplets from the source using the configured traversal direction. For each question and reference answer scope, `final_entity_score` (or `graph_final_entity_score`) contains:

- `answer_within_path`: at least one valid answer was visited, including the initial source and final state.
- `answer_passed`: an answer was visited but the terminal prediction is incorrect. Leaving an answer and later returning to any valid answer does not count.
- `answer_one_hop_away`: the terminal prediction is incorrect, no valid answer has been visited (including the source), and at least one valid answer is reachable from the terminal entity in one legal action in the episode graph, before max-action truncation.
- `remaining_gap`: no valid answer was visited and no valid answer is reachable from the terminal entity in one legal action in the untruncated episode graph.
- `premature_stop`: the model explicitly stopped (`llm_stop`), never visited a valid answer, and a valid answer was one legal hop away. Automatic termination at max steps is not premature stopping by this definition.

Each metric is 0/1 per applicable question. Missing valid answers or an invalid executed trajectory make the metrics unavailable; missing terminal predictions leave only the visited-path metric available. One-hop reachability follows the chosen directionality and uses the selected KG or question-specific annotation graph, never the gold path length alone. The existing overall/per-hop and family-macro aggregation applies to released and Graph-Answer scopes when present. Instance-micro results include metric means, positive counts, and support counts; the CSV compiler exposes the released-answer values. Rates are unconditional over supported questions, not conditional on misses. For each question with a valid replay, a consistent terminal prediction and a nonempty valid-answer set:

- `Hits1 + answer_passed = answer_within_path`.
- `answer_within_path + answer_one_hop_away + remaining_gap = 1`.
- Equivalently, `Hits1 + answer_passed + answer_one_hop_away + remaining_gap = 1`.
- `premature_stop` is a subset of `answer_one_hop_away` and must not be added separately.

These decompositions hold for aggregate rates only when they use the same supported episodes and weighting. Always check the support counts: `answer_within_path` can be available without a terminal prediction, while `remaining_gap` is then unavailable (not a failure by default). The group is called navigation behavior, but the existing metric fields remain under the final-entity result keys for compatibility. Older results without `remaining_gap` retain an unavailable value in the compiler; results produced using the earlier definition of `answer_one_hop_away` must be recomputed for comparable rates.

## Relation-Entity / Relation-Tail Edit Distance (RTED)

RTED is the Levenshtein distance between ordered (relation ID, actual destination entity ID) pairs. Both paths are replayed from the question source. In directed navigation the destination is the triplet tail; in bidirectional navigation a backward step has the canonical head as destination. The reference `Direction` sequence, when supplied in bidirectional mode, is used and checked for continuity; otherwise directions are inferred by replay. The predicted path always uses its own executed direction, not the gold direction. Canonical triplets are not changed. Invalid or non-contiguous paths, inconsistent direction annotations, or relation-only references without entity paths give unavailable RTED for that reference. For multiple references, report the minimum available RTED independently of PED. The relation ID is not replaced by an inverse relation or augmented with a direction flag. As with PED, lower is better and insertions/deletions/substitutions have unit cost. RTED is included in existing overall, per-hop, family-macro, and graph-answer path-fidelity results and the CSV compiler.

RED takes the minimum over the relation chains of every concrete reference path and any separately supplied relation-chain annotations. PED and RTED independently take their minima over the available entity-level references; RED cannot exceed RTED for a scored trajectory because each relation-destination pair projects to its relation ID. For directed paths with the same reference support, PED >= RTED >= RED. For bidirectional paths, canonical PED intentionally ignores traversal direction: two walks can match the same canonical triple while traversing it in opposite directions, yielding PED < RTED. This is not an RTED error; do not clamp either distance. Aggregate comparisons also require common metric support and weighting.

## Answer-conditioned path fidelity

Each path-fidelity aggregate retains its original unconditioned metrics and adds `<metric>_answer_correct` and `<metric>_answer_incorrect` means and support counts. The condition is terminal Hits@1 correctness (not merely visiting an answer earlier). Incorrect episodes, including failures with a scored partial trajectory, stay in the incorrect subset. Unavailable metrics do not contribute to their means. Empty subsets have null means and zero support. The counts `count_answer_correct` and `count_answer_incorrect` count episodes with a path score record. The breakdown is computed overall and per hop, independently for released and Graph-Answer scopes, and for family-macro results by filtering instances before aggregating families. Family-macro support counts families rather than instances. The CSV compiler exports the five primary path metrics and their conditional means/support for the released-answer instance-micro scope.
