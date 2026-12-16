## TODO

### Navigation

- [ ] Implement `--prompting-approach io` and keep the prompt-template interface extensible for future prompt families.
- [ ] Add graph directionality options (`outgoing`, `incoming`, `bidirectional`) and propagate the setting through action indexing, path validation, metrics, and result config.
    - [x] Support outgoing-only (default) and opt-in bidirectional navigation via `--bidirectional`, preserving the original canonical triplets.
    - [x] Propagate bidirectional traversal through action indexing, destination selection, demonstration sampling, reference reconstruction, path validation, metrics, and result metadata.
    - [ ] Add a standalone incoming-only mode if needed, or finalize the supported directionality interface.
- [x] Add configurable `--max-actions` selection policies, such as `first`, seeded random sampling, and question-aware ranking.
- [x] Record both prompt-local option IDs and original sorted graph-action IDs in episode records, especially for truncated tuple prompts and factorized relation-action prompts.
- [ ] Reverify n-shot demonstrations for factorized and hybrid navigation flows.
- [ ] Add support for `--memory-approach none` in n-shot demonstration prompts.
- [ ] Add adaptive context-window handling before termination, such as reducing shown actions or switching from tuple to factorized prompts when possible.
- [ ] Build a human navigation GUI for manually stepping through the graph and answering questions.
- [x] Reuse the standard action prompt for factorized second-stage navigation over the selected relation's edges.
- [x] Add n-shot navigation demonstrations from complete train-set gold trajectories.

- [x] Add question-specific annotation-only navigation and demonstration graphs, without loading the shared KG or mixing annotations between questions.
- [x] Support `--graph-source kg` (default) and `--graph-source annotations`; retain legacy graph-source compatibility in the result compiler.
- [ ] Extend the standalone action-selection preview utility to support bidirectional navigation.
- [ ] Audit reference-path coverage under action caps and selection policies for CWQ-Composition and other high-degree datasets, including actual destination ordering in bidirectional mode.

### Prompting And LLM Calls

- [ ] Add shared one-shot and few-shot prompt templates for subgraph QA.
- [ ] Add zero-context QA evaluation without graph context.
- [ ] Add an optional final-answer generation call after navigation instead of always using the terminal entity as the answer.
- [ ] Add an optional triplet-to-sentence prompt format for subgraph evidence.
- [ ] Add bulk/batch chat execution where supported by the backend.
- [ ] Verify LLM cancellation and model unload behavior across normal completion, timeout, and interruption.
- [x] Set LLM seed through the backend.
- [x] Add timeout and retry handling for long LLM calls.
- [x] Add prompt token estimation and context-window configuration.
- [x] Add support for multiple LLM backends, including OpenWebUI and Ollama.
- [x] Add an option to select thinking mode for LLM calls, which may improve response quality at the cost of more tokens and slower responses. Currently hardcoded into api.

- [x] Add independent entity and relation prompt display modes (`hybrid`, `title`, `id`), with hybrid as the default and no duplicate identity labels.
- [x] Load interchangeable tuple and relation-selection prompt templates from `./prompts` or a custom `--prompt-dir`.
- [x] Add ten schema-independent navigation prompt candidates, retaining the original default verbatim.
- [x] Add three Freebase-specific and three Wikidata-specific navigation prompt candidates.
- [ ] Compare KG-specific candidates against the general styles on the corresponding development splits.
- [ ] Compare all eleven prompt styles on the development split under controlled settings and freeze the selected style before test evaluation.
- [x] Restore the original default template wording, punctuation, and whitespace; add exact-render regression tests.
- [x] Record prompt template hashes and display modes in result metadata and filenames.
- [ ] Verify complete default prompt compatibility against previous runs, including dynamically formatted history, demonstrations, and forward-only action ordering.

### Metrics And Evaluation

- [ ] Revisit path-fidelity metrics and document the intended PED, RED, F1_SG, and F1_REL behavior.
    - [x] Preserve existing canonical-triplet and relation-level metric definitions when enabling bidirectional navigation.
    - [ ] Consolidate formal definitions, multi-reference selection rules, and aggregation/support conventions for all path-fidelity metrics in the documentation.
- [x] Ensure PED and F1_SG correctly support multiple gold answers and multiple valid evidence paths.
- [x] Support multiple-answer and multiple-valid-path navigation evaluation end to end.
- [x] Add validation-split evaluation for navigation hyperparameter tuning.
    - [x] Support `--split-label test`, `dev`, and `validation`, retaining train-only demonstrations and separating non-test results.
- [ ] Revisit final-answer cleanup punctuation rules so abbreviations such as `U.S.A.` are not corrupted.
- [ ] Add regression tests for navigation termination reasons, parse retries, max-action truncation, and context-window failures.
- [ ] Double-check deterministic subgraph prompts across models when seeds are fixed.

- [x] Add stopping-behavior metrics (`answer_within_path`, `answer_passed`, `answer_one_hop_away`, and `premature_stop`) using canonical trajectory replay and the episode graph.
- [x] Refine `answer_one_hop_away` to exclude trajectories that visited any valid answer, while retaining untruncated, direction-aware terminal-neighbor reachability; add regression tests.
- [x] Group the stopping diagnostics as navigation behavior metrics; add `remaining_gap` with support/count aggregation, CSV export, and decomposition regression tests.
- [x] Distinguish explicit model stopping at an answer from automatic termination at an answer.
- [x] Add direction-aware Relation-Entity / Relation-Tail Edit Distance (RTED) with minimum-over-reference scoring.
- [x] Add answer-conditioned path-fidelity metrics (`_answer_correct` and `_answer_incorrect`) with support counts based on terminal-answer correctness.
- [x] Propagate the new path-fidelity and stopping metrics through overall/per-hop, released/Graph-Answer, and family-macro evaluation where applicable; expose the primary instance-micro metrics in the CSV compiler.
- [x] Add regression tests for bidirectional traversal, annotation isolation, split selection, stopping metrics, RTED, answer-conditioned aggregation, and prompt compatibility.
- [ ] Execute the full regression test suite and resolve failures before merging the bidirectional feature branch.
- [ ] Run end-to-end zero-shot and one-shot smoke tests with an LLM backend for outgoing and bidirectional modes, using both KG and annotation graphs.
- [ ] Verify that legacy directed experiments retain the intended metrics and behavior, and compare the new metrics against independently replayed saved trajectories.
- [ ] Add an analysis utility to recompute new metrics from existing saved episodes where corresponding reference paths and KG are available, without rerunning the LLM.
- [ ] Add conditional stopping-error summaries (e.g., passed-answer rate among incorrect terminal predictions), with explicit denominators and support counts.
- [ ] Update analysis and plotting utilities to distinguish split, KG variant, graph source, display mode, prompt fingerprint, and directionality; prevent incompatible runs from being pooled.

### Data And Architecture

- [x] Add a dataset preprocessing/download script that fetches the supported datasets from Hugging Face (or a configured mirror) and materializes the required files under `./data/<dataset_name>/` using the repository's expected dataset structure.
- [x] Replace hard-coded per-model constants and parameter definitions with validated model profile files referenced at runtime, including sanity checks for required fields, context limits, capabilities, and backend model resolution.
- [ ] Add dataset compatibility checks for required columns and optional fields before launching long runs.
- [x] Allow configurable title-map column names, such as `QID`/`Property` or `EID`/`RID`, for datasets like MetaQA.
- [x] Allow custom KG triplet filenames and QA filename prefixes.
- [x] Decide whether navigation parsing should accept JSON responses with `action` and `stop` plus extra fields, or continue requiring the exact schema.
- [ ] Add support notes or adapters for additional KGQA datasets such as MetaQA and PathQuestion.
    - [x] Add PQ/PQL experiment scripts for Source and Filtered KG/QA variants.
    - [x] Centralize dataset-specific navigation defaults and reuse them in batch runners and prompt sweeps; select Filtered by default for PQ/PQL, with explicit Source overrides.
    - [x] Split dataset defaults into individual JSON cards and provide a copyable template, automatic card discovery, validation, and regression tests.
    - [x] Support shared DATASETS/MODEL_CONFIG/PROMPTING_MODES shorthand for dev prompt sweeps, preserving explicit runner arguments and protecting against silent dataset/model fallback.
    - [x] Restore detailed per-run configuration summaries in batch launchers and prompt sweeps; check parity with the legacy PQ/PQL launcher.
    - [x] Add CWQ-style QA column compatibility (`Path`/`Paths`, `Rel-Key`, and `Direction`) for canonical bidirectional navigation.
    - [ ] Document dataset-specific setup, required columns, graph variants, and evaluation commands for PQ/PQL, CWQ-Composition, and MetaQA; verify end-to-end compatibility.
- [x] Support datasets with optional entity/relation title mappings.
    - [x] Allow null title-map column fields in dataset cards and use raw ID display for unencoded Kinship.
- [x] Split shared LLM client logic from subgraph and navigation task clients.
- [ ] Add preflight checks for annotated path continuity, direction alignment, source/answer consistency, and reference-triplet membership in the selected KG before long experiments.
- [ ] Ensure result paths and metadata uniquely distinguish KG triplet files and QA prefixes (including Source/Filtered variants), explicit question subsets, and other experiment settings that can currently share filenames.
- [x] Add a reproducible CWQ-Composition experiment script with dataset-specific directionality, title-map columns, graph source, split, and prompt settings.
