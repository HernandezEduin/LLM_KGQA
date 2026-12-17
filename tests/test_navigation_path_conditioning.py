"""Tests for answer-conditioned path fidelity."""
import unittest
from utils.kgqa_navigation_metrics import aggregate_path_fidelity_by_answer


class PathConditioningTests(unittest.TestCase):
    def test_conditional_means_and_support(self):
        scores = [{"PED": 0., "RTED": 0., "RED": 0.},
                  {"PED": 2., "RTED": 1., "RED": 0.},
                  {"PED": None, "RTED": None, "RED": 2.}]
        result = aggregate_path_fidelity_by_answer(scores, [True, False, False])
        self.assertEqual(result["PED"], 1.)
        self.assertEqual(result["PED_answer_correct"], 0.)
        self.assertEqual(result["PED_answer_incorrect"], 2.)
        self.assertEqual(result["RTED_answer_incorrect"], 1.)
        self.assertEqual(result["PED_answer_incorrect_support"], 1)
        self.assertEqual(result["RED_answer_incorrect"], 1.)
        self.assertEqual(result["count_answer_incorrect"], 2)

    def test_empty_subsets_and_alignment(self):
        result = aggregate_path_fidelity_by_answer([{"PED": 0.}], [True])
        self.assertIsNone(result["PED_answer_incorrect"])
        self.assertEqual(result["PED_answer_incorrect_support"], 0)
        self.assertEqual(result["count_answer_incorrect"], 0)
        with self.assertRaises(ValueError):
            aggregate_path_fidelity_by_answer([{"PED": 0.}], [])

    def test_family_macro_filters_first(self):
        from kgqa_navigation import aggregate_family_path_fidelity
        scores = [{"PED": 0.}, {"PED": 2.}, {"PED": 4.}, {"PED": 8.}]
        result = aggregate_family_path_fidelity(
            scores, [True, False, False, False], ["a", "a", "a", "b"],
        )
        self.assertEqual(result["PED_answer_correct"], 0.)
        self.assertEqual(result["PED_answer_incorrect"], 5.5)
        self.assertEqual(result["PED_answer_incorrect_support"], 2)


if __name__ == "__main__":
    unittest.main()
