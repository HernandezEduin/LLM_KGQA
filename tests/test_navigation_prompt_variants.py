"""Validate all development prompt candidates without an LLM backend."""

import unittest

from utils.navigation_prompt import DEFAULT_PROMPT_DIR, NavigationPromptStyle, REQUIRED_FIELDS


class NavigationPromptVariantTests(unittest.TestCase):
    def test_all_styles_load_and_render(self):
        variant_names = (
            "01_concise",
            "02_stop_first",
            "03_constraint_completion",
            "04_relation_composition",
            "05_candidate_comparison",
            "06_direction_aware",
            "07_evidence_grounded",
            "08_answer_type",
            "09_schema_aware",
            "10_recovery_aware",
            "11_freebase_predicates",
            "12_freebase_cvt",
            "13_freebase_inverse_composition",
            "14_wikidata_properties",
            "15_wikidata_semantic_vs_metadata",
            "16_wikidata_statement_context",
        )
        roots = [DEFAULT_PROMPT_DIR] + [
            DEFAULT_PROMPT_DIR / "variants" / name for name in variant_names
        ]
        fingerprints = set()
        baseline = NavigationPromptStyle()
        for root in roots:
            with self.subTest(style=root.name):
                style = NavigationPromptStyle(root)
                self.assertNotIn(style.fingerprint, fingerprints)
                fingerprints.add(style.fingerprint)
                for stage, fields in REQUIRED_FIELDS.items():
                    values = {name: "VALUE_" + name for name in fields}
                    rendered = style.render(stage, **values)
                    for value in values.values():
                        self.assertIn(value, rendered)
                    # Response examples and all controller-owned state fields
                    # remain exactly as in the baseline.
                    suffix = "Return exactly one JSON object"
                    self.assertEqual(
                        rendered[rendered.index(suffix):],
                        suffix + baseline.render(stage, **values).split(suffix, 1)[1],
                    )
        self.assertEqual(len(fingerprints), 17)


if __name__ == "__main__":
    unittest.main()
