"""Regression tests for the development prompt sweep, without model inference."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP = REPO_ROOT / "scripts" / "kgqa_navigation_prompt_sweep.sh"
GENERAL = [
    "default", "01_concise", "02_stop_first", "03_constraint_completion",
    "04_relation_composition", "05_candidate_comparison", "06_direction_aware",
    "07_evidence_grounded", "08_answer_type", "09_schema_aware",
    "10_recovery_aware",
]
FREEBASE = [
    "11_freebase_predicates", "12_freebase_cvt",
    "13_freebase_inverse_composition",
]
WIKIDATA = [
    "14_wikidata_properties", "15_wikidata_semantic_vs_metadata",
    "16_wikidata_statement_context",
]
RUNNER_ARGS = [
    "--dataset", "cwq_composition", "--hops", "n",
    "--entity-id-col", "MID", "--relation-id-col", "RID",
    "--graph-source", "kg", "--triplets-file", "triplets.txt",
    "--bidirectional", "--model-config", "configs/models/qwen3.5.json",
    "--entity-display", "hybrid", "--relation-display", "id",
    "--navigation-approach", "tuple", "--memory-approach", "full",
    "--prompting-approach", "one-shot", "--n-shots", "1",
    "--demo-history-mode", "full", "--demo-max-actions", "5",
    "--max-navigation-steps", "5", "--max-actions", "200",
    "--max-actions-policy", "first", "--context-window", "32768",
    "--structured-output", "--temperature", "0", "--seed", "42",
    "--timeout", "15", "--max-parse-retries", "0",
]


class NavigationPromptSweepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "calls"
        self.python = self.root / "python"
        self.python.write_text(
            '#!/usr/bin/env bash\n'
            'printf "%s\\0" "$@" >> "$SWEEP_CALL_LOG"\n'
            'printf "\\0" >> "$SWEEP_CALL_LOG"\n'
        )
        self.python.chmod(0o755)
        self.env = os.environ.copy()
        for key in (
            "KG_SCHEMA", "RESULT_ROOT", "PYTHON_BIN", "DATASET_CONFIG_DIR",
            "DATASET_CONFIG_PYTHON", "DATASET_VARIANT", "DATASET_VARIANTS",
            "DATASETS", "MODEL_CONFIG", "PROMPTING_MODES",
            "QA_FILE_PREFIX", "BIDIRECTIONAL", "ENTITY_DISPLAY",
            "RELATION_DISPLAY", "MAX_ACTIONS_POLICY",
        ):
            self.env.pop(key, None)
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        self.env["SWEEP_CALL_LOG"] = str(self.log)

    def run_sweep(self, args, **overrides):
        if self.log.exists():
            self.log.unlink()
        return subprocess.run(
            ["bash", str(SWEEP), *args],
            env={**self.env, **overrides}, cwd=REPO_ROOT,
            capture_output=True, text=True, check=False,
        )

    def assert_calls(self, styles, result_root):
        calls = [
            call.decode().split("\0")
            for call in self.log.read_bytes().split(b"\0\0")
            if call
        ]
        expected = [
            [
                "./kgqa_navigation.py", *RUNNER_ARGS, "--split-label", "dev",
                "--prompt-dir",
                "./prompts" if style == "default" else f"./prompts/variants/{style}",
                "--result-dir", result_root,
            ]
            for style in styles
        ]
        self.assertEqual(calls, expected)

    def test_schema_families_and_runner_arguments(self):
        for schema, styles in (
            (None, GENERAL),
            ("general", GENERAL),
            ("freebase", GENERAL + FREEBASE),
            ("wikidata", GENERAL + WIKIDATA),
            ("all", GENERAL + FREEBASE + WIKIDATA),
        ):
            with self.subTest(schema=schema):
                env = {} if schema is None else {"KG_SCHEMA": schema}
                result = self.run_sweep(RUNNER_ARGS, **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_calls(styles, "./results/navigation/prompt_sweep")

    def test_custom_python_and_result_root(self):
        custom_python = self.root / "custom python"
        self.python.rename(custom_python)
        result_root = str(self.root / "custom results")
        result = self.run_sweep(
            RUNNER_ARGS, KG_SCHEMA="freebase",
            PYTHON_BIN=str(custom_python), RESULT_ROOT=result_root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_calls(GENERAL + FREEBASE, result_root)

    def test_invalid_schema_and_reserved_flags_fail_before_runner(self):
        result = self.run_sweep(RUNNER_ARGS, KG_SCHEMA="unknown")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.log.exists())
        for arg in ("--split-label", "--prompt-dir=x", "--result-dir=x"):
            with self.subTest(arg=arg):
                result = self.run_sweep([*RUNNER_ARGS, arg])
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
