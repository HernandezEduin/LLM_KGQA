"""Dataset configuration and launcher tests (no LLM or dataset required)."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SWEEP = "kgqa_navigation_prompt_sweep.sh"


class NavigationDatasetDefaultsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "calls"
        mock = self.root / "python"
        mock.write_text(
            '#!/usr/bin/env bash\n'
            'printf "%s\\0" "$@" >> "$CALL_LOG"\n'
            'printf "\\0" >> "$CALL_LOG"\n'
        )
        mock.chmod(0o755)
        self.env = os.environ.copy()
        for name in (
            "DATASET_VARIANT", "DATASET_VARIANTS", "DATASETS", "MODEL_CONFIG",
            "DATASET_CONFIG_DIR", "DATASET_CONFIG_PYTHON",
            "PROMPTING_MODES", "KG_SCHEMA", "RESULT_ROOT", "QA_FILE_PREFIX",
            "ENTITY_DISPLAY", "RELATION_DISPLAY", "BIDIRECTIONAL",
            "MAX_ACTIONS_POLICY", "MAX_QUESTIONS", "SHOW_NAVIGATION", "DEBUG",
            "SPLIT_LABEL", "PROMPT_DIR", "PYTHON_BIN",
        ):
            self.env.pop(name, None)
        self.env.update(PYTHON_BIN=str(mock), CALL_LOG=str(self.log))

    def invoke(self, script, args=(), **env):
        if self.log.exists():
            self.log.unlink()
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / script), *args],
            env={**self.env, **env}, cwd=ROOT,
            capture_output=True, text=True, check=False,
        )
        calls = []
        if self.log.exists():
            calls = [
                call.decode().split("\0")
                for call in self.log.read_bytes().split(b"\0\0") if call
            ]
        return result, calls

    def value(self, args, flag):
        matching = [x.split("=", 1)[1] for x in args if x.startswith(flag + "=")]
        matching += [args[i + 1] for i, x in enumerate(args) if x == flag]
        self.assertEqual(len(matching), 1, (flag, args))
        return matching[0]

    def assert_profile(self, args, profile):
        for flag, expected in profile.items():
            if expected is None:
                self.assertNotIn(flag, args)
                self.assertFalse(any(x.startswith(flag + "=") for x in args))
            elif expected is True:
                self.assertIn(flag, args)
            else:
                self.assertEqual(self.value(args, flag), str(expected))

    def test_profiles_in_prompt_sweep(self):
        for dataset, hops, steps, actions, context, ids, variant, prefix, bidi, rel_display in (
            ("kinship", "n", 3, 100, 8192, (None, None), "triplets.txt", None, None, "id"),
            ("mquake_single", "n", 4, 200, 32768, ("QID", "Property"), "triplets.txt", None, None, "hybrid"),
            ("mquake_multi", "n", 4, 200, 32768, ("QID", "Property"), "triplets.txt", None, None, "hybrid"),
            ("metaqa", "n", 3, 200, 32768, ("EID", "RID"), "triplets.txt", None, None, "hybrid"),
            ("pq", "n", 3, 200, 32768, ("EID", "RID"), "filtered_triplets.txt", "filtered", None, "hybrid"),
            ("pql", "n", 3, 200, 32768, ("EID", "RID"), "filtered_triplets.txt", "filtered", None, "hybrid"),
            ("cwq_composition", "n", 5, 200, 32768, ("MID", "RID"), "triplets.txt", None, True, "id"),
        ):
            with self.subTest(dataset=dataset):
                result, calls = self.invoke(SWEEP, ["--dataset", dataset])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 11)
                self.assert_profile(calls[0], {
                    "--dataset": dataset, "--hops": hops,
                    "--max-navigation-steps": steps, "--max-actions": actions,
                    "--context-window": context, "--entity-id-col": ids[0],
                    "--relation-id-col": ids[1], "--triplets-file": variant,
                    "--qa-file-prefix": prefix, "--bidirectional": bidi,
                    "--relation-display": rel_display,
                    "--entity-display": "id" if dataset == "kinship" else "hybrid",
                    "--graph-source": "kg", "--split-label": "dev",
                    "--max-actions-policy": "first",
                    "--result-dir": "./results/navigation/prompt_sweep" +
                        ("/filtered" if dataset in ("pq", "pql") else ""),
                })

    def test_pq_pair_selection_and_explicit_overrides(self):
        result, calls = self.invoke(
            SWEEP, ["--dataset=pql", "--triplets-file=source_triplets.txt",
                    "--max-actions=300", "--relation-display", "id"],
            KG_SCHEMA="auto",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 14)
        self.assert_profile(calls[0], {
            "--triplets-file": "source_triplets.txt", "--qa-file-prefix": "source",
            "--max-actions": 300, "--relation-display": "id",
            "--result-dir": "./results/navigation/prompt_sweep/source",
        })
        result, calls = self.invoke(SWEEP, ["--dataset", "pq"], DATASET_VARIANT="source")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_profile(calls[0], {"--triplets-file": "source_triplets.txt",
                                       "--qa-file-prefix": "source"})
        for args, env in (
            (["--triplets-file", "source_triplets.txt", "--qa-file-prefix", "filtered"], {}),
            (["--triplets-file", "other.txt"], {}),
            (["--qa-file-prefix", "source"], {"DATASET_VARIANT": "filtered"}),
            ([], {"DATASET_VARIANT": "nope"}),
        ):
            with self.subTest(args=args, env=env):
                result, calls = self.invoke(SWEEP, ["--dataset", "pq", *args], **env)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(calls, [])

    def test_cwq_variants_and_environment_overrides(self):
        for variant, graph, filename in (
            ("original", "kg", "triplets.txt"), ("seeds", "kg", "seeds.txt"),
            ("annotations", "annotations", None),
        ):
            with self.subTest(variant=variant):
                result, calls = self.invoke(
                    SWEEP, ["--dataset", "cwq_composition"], DATASET_VARIANT=variant,
                    QA_FILE_PREFIX="cwq", BIDIRECTIONAL="false",
                    ENTITY_DISPLAY="title", RELATION_DISPLAY="title",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_profile(calls[0], {
                    "--graph-source": graph, "--triplets-file": filename,
                    "--qa-file-prefix": "cwq", "--bidirectional": None,
                    "--entity-display": "title", "--relation-display": "title",
                    "--result-dir": "./results/navigation/prompt_sweep" +
                        ("" if variant == "original" else "/" + variant),
                })

    def test_batch_launchers(self):
        result, calls = self.invoke("kgqa_navigation_pq.sh", MODEL_CONFIG="local.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([self.value(c, "--dataset") for c in calls], ["pq", "pql"])
        for call in calls:
            self.assert_profile(call, {
                "--triplets-file": "filtered_triplets.txt", "--qa-file-prefix": "filtered",
                "--result-dir": "./results/navigation/filtered", "--n-shots": 1,
                "--split-label": "test", "--model-config": "local.json",
            })
        result, calls = self.invoke("kgqa_navigation_pq.sh", MODEL_CONFIG="local.json",
                                    DATASET_VARIANTS="filtered source")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 4)
        self.assertEqual([self.value(c, "--qa-file-prefix") for c in calls],
                         ["filtered", "source", "filtered", "source"])
        result, calls = self.invoke("kgqa_navigation_runs.sh", MODEL_CONFIG="local.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 6)
        self.assertEqual([self.value(c, "--dataset") for c in calls],
                         ["kinship", "mquake_single", "mquake_multi"] * 2)
        self.assertEqual([self.value(c, "--n-shots") for c in calls], ["0"] * 3 + ["1"] * 3)
        result, calls = self.invoke("kgqa_navigation_cwq.sh", MODEL_CONFIG="local.json",
                                    DATASET_VARIANT="annotations", MAX_QUESTIONS="5",
                                    SPLIT_LABEL="dev", SHOW_NAVIGATION="true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assert_profile(call, {
                "--dataset": "cwq_composition", "--graph-source": "annotations",
                "--triplets-file": None, "--bidirectional": True,
                "--split-label": "dev", "--max-questions": 5,
                "--show-navigation": True, "--result-dir": "./results/navigation/annotations",
            })

    def test_legacy_pq_config_and_restored_run_summary(self):
        # Match the original standalone PQ/PQL launcher with the same model
        # and variants, rather than comparing different default run matrices.
        result, calls = self.invoke("kgqa_navigation_pq.sh",
                                    MODEL_CONFIG="configs/models/qwen3.5.json",
                                    DATASET_VARIANTS="filtered source")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 4)
        for call in calls:
            variant = self.value(call, "--qa-file-prefix")
            self.assert_profile(call, {
                "--model-config": "configs/models/qwen3.5.json", "--hops": "n",
                "--triplets-file": f"{variant}_triplets.txt", "--entity-id-col": "EID",
                "--relation-id-col": "RID", "--max-navigation-steps": 3,
                "--prompting-approach": "one-shot", "--n-shots": 1,
                "--demo-history-mode": "full", "--demo-max-actions": 5,
                "--max-actions": 200, "--context-window": 32768, "--navigation-approach": "tuple",
                "--memory-approach": "full", "--result-dir": f"./results/navigation/{variant}",
                "--seed": 42, "--temperature": 0, "--timeout-cooldown": 0,
                "--max-parse-retries": 0, "--structured-output": True, "--timeout": 15,
                "--graph-source": "kg", "--entity-display": "hybrid",
                "--relation-display": "hybrid", "--max-actions-policy": "first",
                "--split-label": "test", "--prompt-dir": "./prompts", "--bidirectional": None,
            })
        for label, value in (
            ("Dataset", "pql"), ("Variant", "source"), ("Triplets", "source_triplets.txt"),
            ("QA prefix", "source"), ("Model profile", "configs/models/qwen3.5.json"),
            ("Prompting", "one-shot"), ("Structured", "true"), ("Max steps", "3"),
            ("Max actions", "200"), ("Context window", "32768"), ("Temperature", "0"),
            ("Seed", "42"), ("Result directory", "./results/navigation/source"),
        ):
            self.assertIn(f"{label + ':':23} {value}\n", result.stdout)

    def test_summary_uses_actual_zero_shot_and_annotation_settings(self):
        result, calls = self.invoke("kgqa_navigation_cwq.sh", DATASET_VARIANT="annotations",
                                    MODEL_CONFIG="local.json", PROMPTING_MODES="zero-shot")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        for label, value in (("Graph source", "annotations"), ("Triplets", "not loaded (annotation graph)"),
                             ("Prompting", "zero-shot"), ("Shots", "0"), ("Direction", "bidirectional")):
            self.assertIn(f"{label + ':':23} {value}\n", result.stdout)
        self.assertNotIn("Demo max actions:", result.stdout)

    def test_auto_schema_family(self):
        for dataset, expected, specialized in (
            ("kinship", 11, None),
            ("metaqa", 11, None),
            ("mquake_single", 14, "14_wikidata_properties"),
            ("cwq_composition", 14, "11_freebase_predicates"),
        ):
            with self.subTest(dataset=dataset):
                result, calls = self.invoke(SWEEP, ["--dataset", dataset], KG_SCHEMA="auto")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), expected)
                if specialized:
                    self.assertIn("./prompts/variants/" + specialized,
                                  [self.value(c, "--prompt-dir") for c in calls])
        result, calls = self.invoke(SWEEP, ["--dataset", "outside"], KG_SCHEMA="auto")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(calls, [])

    def test_copy_template_and_discover_new_card(self):
        template = ROOT / "configs" / "datasets" / "_template.json"
        card = json.loads(template.read_text())
        card["name"] = "new_benchmark"
        card["kg_schema"] = "wikidata"
        card["navigation"]["max_navigation_steps"] = 7
        card["navigation"]["max_actions"] = 123
        card["default_variant"] = "reduced"
        card["variants"]["reduced"] = {
            "graph_source": "kg", "triplets_file": "small_graph.txt",
            "qa_file_prefix": "small", "result_suffix": "reduced",
        }
        card_dir = self.root / "dataset cards"
        card_dir.mkdir()
        (card_dir / "new_benchmark.json").write_text(json.dumps(card))
        result, calls = self.invoke(
            SWEEP, ["--dataset", "new_benchmark", "--max-actions", "99"],
            DATASET_CONFIG_DIR=str(card_dir), KG_SCHEMA="auto",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 14)
        self.assert_profile(calls[0], {
            "--dataset": "new_benchmark", "--max-navigation-steps": 7,
            "--max-actions": 99, "--triplets-file": "small_graph.txt",
            "--qa-file-prefix": "small",
            "--result-dir": "./results/navigation/prompt_sweep/reduced",
        })
        result, calls = self.invoke(
            "kgqa_navigation_runs.sh", DATASETS="new_benchmark",
            DATASET_CONFIG_DIR=str(card_dir), MODEL_CONFIG="local.json",
            PROMPTING_MODES="one-shot",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assert_profile(calls[0], {
            "--dataset": "new_benchmark", "--max-actions": 123,
            "--triplets-file": "small_graph.txt", "--qa-file-prefix": "small",
            "--result-dir": "./results/navigation/reduced",
        })

    def test_independent_optional_title_map_columns(self):
        template = ROOT / "configs" / "datasets" / "_template.json"
        card = json.loads(template.read_text())
        card_dir = self.root / "cards"
        card_dir.mkdir()
        for missing, present in (("entity_id_col", "relation_id_col"),
                                 ("relation_id_col", "entity_id_col")):
            with self.subTest(missing=missing):
                card["name"] = "partially_encoded"
                card["navigation"]["entity_id_col"] = "EID"
                card["navigation"]["relation_id_col"] = "RID"
                card["navigation"][missing] = None
                (card_dir / "partially_encoded.json").write_text(json.dumps(card))
                result, calls = self.invoke(
                    SWEEP, ["--dataset", "partially_encoded"], DATASET_CONFIG_DIR=str(card_dir),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_profile(calls[0], {
                    "--" + missing.replace("_", "-"): None,
                    "--" + present.replace("_", "-"): card["navigation"][present],
                })

    def test_invalid_card_does_not_launch_runner(self):
        template = ROOT / "configs" / "datasets" / "_template.json"
        card_dir = self.root / "cards"
        card_dir.mkdir()
        card_path = card_dir / "broken.json"
        for problem in ("name", "max_actions", "variant", "annotation_triplets"):
            with self.subTest(problem=problem):
                card = json.loads(template.read_text())
                card["name"] = "broken"
                if problem == "name":
                    card["name"] = "wrong_name"
                elif problem == "max_actions":
                    card["navigation"]["max_actions"] = -1
                elif problem == "variant":
                    card["default_variant"] = "missing"
                else:
                    card["variants"]["original"]["graph_source"] = "annotations"
                card_path.write_text(json.dumps(card))
                result, calls = self.invoke(
                    SWEEP, ["--dataset", "broken"], DATASET_CONFIG_DIR=str(card_dir),
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("Invalid navigation dataset configuration", result.stderr)
                self.assertEqual(calls, [])

    def test_template_is_not_a_recognized_dataset(self):
        result, calls = self.invoke(SWEEP, ["--dataset", "_template"], KG_SCHEMA="auto")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(calls, [])

    def test_exact_shorthand_command_uses_kinship_and_qwen_profile(self):
        result, calls = self.invoke(
            SWEEP, DATASETS="kinship", MODEL_CONFIG="configs/models/qwen3.5.json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 11)
        for args in calls:
            self.assert_profile(args, {
                "--dataset": "kinship", "--model-config": "configs/models/qwen3.5.json",
                "--split-label": "dev", "--hops": "n", "--max-navigation-steps": 3,
                "--max-actions": 100, "--context-window": 8192, "--graph-source": "kg",
                "--triplets-file": "triplets.txt", "--bidirectional": None,
                "--entity-id-col": None, "--relation-id-col": None,
                "--entity-display": "id", "--relation-display": "id",
                "--prompting-approach": "one-shot", "--n-shots": 1,
                "--demo-history-mode": "full", "--demo-max-actions": 5,
                "--structured-output": True, "--navigation-approach": "tuple",
                "--memory-approach": "full", "--temperature": 0, "--seed": 42,
                "--timeout": 15, "--timeout-cooldown": 0, "--max-parse-retries": 0,
                "--result-dir": "./results/navigation/prompt_sweep",
            })

    def test_shorthand_explicit_flags_win(self):
        result, calls = self.invoke(
            SWEEP, ["--dataset=pql", "--model-config", "chosen.json",
                    "--prompting-approach=zero-shot", "--max-actions", "77", "--timeout=25"],
            DATASETS="kinship", MODEL_CONFIG="other.json", PROMPTING_MODES="one-shot",
            MAX_QUESTIONS="5", SHOW_NAVIGATION="true", DEBUG="true", KG_SCHEMA="auto",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 14)
        self.assert_profile(calls[0], {
            "--dataset": "pql", "--model-config": "chosen.json",
            "--prompting-approach": "zero-shot", "--n-shots": 0,
            "--max-actions": 77, "--timeout": 25, "--max-questions": 5,
            "--show-navigation": True, "--debug": True,
            "--triplets-file": "filtered_triplets.txt", "--qa-file-prefix": "filtered",
        })
        for label, value in (("Model profile", "chosen.json"), ("Max actions", "77"),
                             ("Timeout (s)", "25"), ("Prompting", "zero-shot"),
                             ("Split", "dev"), ("Prompt directory", "./prompts/variants/01_concise")):
            self.assertIn(f"{label + ':':23} {value}\n", result.stdout)

    def test_shorthand_multiple_datasets_and_modes(self):
        result, calls = self.invoke(
            SWEEP, DATASETS="kinship mquake_single", MODEL_CONFIG="local.json",
            PROMPTING_MODES="zero-shot one-shot", KG_SCHEMA="auto",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 50)
        self.assertEqual([self.value(args, "--dataset") for args in calls],
                         ["kinship"] * 22 + ["mquake_single"] * 28)
        self.assertEqual([self.value(args, "--n-shots") for args in calls],
                         ["0"] * 11 + ["1"] * 11 + ["0"] * 14 + ["1"] * 14)

    def test_shorthand_variant_matrix_is_separated(self):
        result, calls = self.invoke(
            SWEEP, DATASETS="pq", MODEL_CONFIG="local.json",
            DATASET_VARIANTS="filtered source", RESULT_ROOT="./custom/",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 22)
        self.assertEqual([self.value(args, "--qa-file-prefix") for args in calls],
                         ["filtered"] * 11 + ["source"] * 11)
        self.assertEqual([self.value(args, "--result-dir") for args in calls],
                         ["./custom/filtered"] * 11 + ["./custom/source"] * 11)

    def test_invalid_shorthand_never_falls_back_to_python_defaults(self):
        for env in (
            {}, {"DATASETS": "kinship"}, {"MODEL_CONFIG": "local.json"},
            {"DATASETS": "unknown", "MODEL_CONFIG": "local.json"},
            {"DATASETS": "kinship", "MODEL_CONFIG": "local.json", "PROMPTING_MODES": "invalid"},
        ):
            with self.subTest(env=env):
                result, calls = self.invoke(SWEEP, **env)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(calls, [])

    def test_custom_dataset_passthrough(self):
        result, calls = self.invoke(SWEEP, ["--dataset", "outside", "--max-actions", "123"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[0], [
            "./kgqa_navigation.py", "--dataset", "outside", "--max-actions", "123",
            "--split-label", "dev", "--prompt-dir", "./prompts",
            "--result-dir", "./results/navigation/prompt_sweep",
        ])


if __name__ == "__main__":
    unittest.main()
