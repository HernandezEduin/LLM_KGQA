"""Regression tests for navigation display, templates, and isolated annotation graphs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from model.navigation_llm_client import NavigationLLMKGQAClient
from utils.graph_utils import build_outgoing_index
from utils.kgqa_navigation_utils import build_annotation_graph, sample_navigation_demonstrations
from utils.navigation_prompt import DEFAULT_PROMPT_DIR, NavigationPromptStyle, format_reference


class NavigationOptionsTests(unittest.TestCase):
    def setUp(self):
        self.first = {
            "Question": "first", "Source-Entity": "s", "Answer-Entity": "a",
            "Path": [[("a", "r", "s")]], "Hops": 1,
        }
        self.second = {
            "Question": "second", "Source-Entity": "s", "Answer-Entity": "b",
            "Multi-Paths": [[[("s", "r", "b")]]], "Hops": 1,
        }

    def test_display_modes(self):
        mapping = {"Q1": "Alice", "Q2": "Q2"}
        self.assertEqual(format_reference("Q1", mapping), "Alice (Q1)")
        self.assertEqual(format_reference("Q1", mapping, "title"), "Alice")
        self.assertEqual(format_reference("Q1", mapping, "id"), "Q1")
        self.assertEqual(format_reference("Q2", mapping), "Q2")
        self.assertEqual(format_reference("Q3", mapping, "title"), "Q3")

    def test_question_local_graphs(self):
        first = build_annotation_graph(self.first, True)
        second = build_annotation_graph(self.second, True)
        self.assertEqual(first, {("a", "r", "s")})
        self.assertEqual(second, {("s", "r", "b")})
        self.assertEqual(build_outgoing_index(first, True)["s"], [("a", "r", "s")])
        self.assertEqual(build_outgoing_index(second, True)["s"], [("s", "r", "b")])
        with self.assertRaises(ValueError):
            build_annotation_graph(self.first, False)
        with self.assertRaises(ValueError):
            build_annotation_graph({"Question": "missing", "Path-Key": "r"}, True)
        with self.assertRaises(ValueError):
            build_annotation_graph({**self.first, "Answer-Entity": "b"}, True)

    def test_annotation_demonstrations_are_isolated(self):
        import pandas as pd
        records = sample_navigation_demonstrations(
            pd.DataFrame([self.first, self.second]).fillna(""), {}, {}, 2, 42,
            bidirectional=True, annotation_only=True,
        )
        for demo in records:
            expected = self.first if demo["question"] == "first" else self.second
            self.assertEqual(set(demo["annotation_triplets"]), build_annotation_graph(expected, True))
        client = object.__new__(NavigationLLMKGQAClient)
        client.entity_display = "id"
        client.relation_display = "id"
        # If formatting used a shared index, the deliberately empty index would fail.
        rendered = client.format_navigation_demonstrations(records, {}, {}, {}, bidirectional=True)
        self.assertIn("(a, r, s)", rendered)
        self.assertIn("(s, r, b)", rendered)

    def test_prompt_templates_and_mixed_modes(self):
        client = object.__new__(NavigationLLMKGQAClient)
        client.entity_display = "title"
        client.relation_display = "id"
        client.prompt_style = NavigationPromptStyle()
        prompt, history = client.prepare_navigation_prompt(
            question="Who?", start_node="s", current_entity="a",
            history=[("a", "r", "s")], actions=[("a", "r", "s")],
            step=2, max_steps=5, entity_title={"s": "Source", "a": "Alice"},
            relation_title={"r": "RELATION TITLE"}, bidirectional=True,
        )
        self.assertIn("(Alice, r, Source)", history)
        self.assertIn("[forward; destination: Source]", prompt)
        self.assertNotIn("RELATION TITLE", prompt)
        self.assertNotIn("Alice (a)", prompt)
        self.assertIn('{"action": 0, "stop": true}', prompt)
        self.assertIn("Who?", prompt)

    def test_custom_style_and_validation(self):
        original = NavigationPromptStyle()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for stage in ("tuple", "relation"):
                name = f"navigation_{stage}.txt"
                content = (DEFAULT_PROMPT_DIR / name).read_text(encoding="utf-8")
                (root / name).write_text("Custom style\n" + content, encoding="utf-8")
            custom = NavigationPromptStyle(root)
            self.assertNotEqual(custom.fingerprint, original.fingerprint)
            self.assertTrue(custom.templates["tuple"].template.startswith("Custom style"))
            (root / "navigation_tuple.txt").write_text("$question", encoding="utf-8")
            with self.assertRaises(ValueError):
                NavigationPromptStyle(root)


if __name__ == "__main__":
    unittest.main()
