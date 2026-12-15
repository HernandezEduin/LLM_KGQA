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

The original templates in this directory are the unchanged baseline. Ten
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

All styles are intended for Freebase, Wikidata, and other KGs. They do not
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
