"""Regression tests for relation/destination edit distance."""
import unittest
from utils.kgqa_navigation_metrics import (
    relation_destination_sequence, score_path_fidelity,
    score_path_fidelity_against_references,
)


class RTEDTests(unittest.TestCase):
    def test_recovery_is_less_penalized(self):
        gold = [("s", "r1", "a"), ("a", "r2", "b"), ("b", "r3", "c")]
        pred = [("s", "r1", "x"), ("x", "r2", "b"), ("b", "r3", "c")]
        score = score_path_fidelity(pred, gold, start_entity="s")
        self.assertEqual(score["PED"], 2.)
        self.assertEqual(score["RTED"], 1.)
        self.assertEqual(score["RED"], 0.)
        self.assertEqual(score_path_fidelity(pred, gold)["RTED"], 1.)

    def test_backward_reference_and_prediction(self):
        gold = [("a", "r1", "s"), ("a", "r2", "b"), ("c", "r3", "b")]
        directions = ["<-", "->", "<-"]
        self.assertEqual(relation_destination_sequence(gold, "s", True, directions),
                         [("r1", "a"), ("r2", "b"), ("r3", "c")])
        self.assertEqual(score_path_fidelity(gold, gold, start_entity="s",
                         bidirectional=True, reference_directions=directions)["RTED"], 0.)
        self.assertEqual(score_path_fidelity(gold, gold, start_entity="s",
                         bidirectional=True)["RTED"], 0.)
        pred = [("s", "r1", "x"), ("x", "r2", "b"), ("c", "r3", "b")]
        self.assertEqual(score_path_fidelity(pred, gold, start_entity="s",
                         bidirectional=True, reference_directions=directions)["RTED"], 1.)

    def test_invalid_and_missing_annotations(self):
        gold = [("a", "r", "s")]
        self.assertIsNone(score_path_fidelity(gold, gold, start_entity="s",
                          bidirectional=True, reference_directions=["->"])["RTED"])
        self.assertIsNone(score_path_fidelity(gold, gold, start_entity="s",
                          bidirectional=True, reference_directions=["<-", "->"])["RTED"])
        self.assertIsNone(score_path_fidelity(gold, gold, start_entity="s")["RTED"])
        self.assertIsNone(score_path_fidelity([], reference_relation_chain=["r"])["RTED"])
        self.assertEqual(score_path_fidelity([], gold, start_entity="s",
                         bidirectional=True)["RTED"], 1.)

    def test_minimum_across_references(self):
        first = [("s", "r", "a"), ("a", "p", "b")]
        second = [("s", "r", "x"), ("x", "p", "b")]
        score = score_path_fidelity_against_references(iter(second), [first, second],
                                                      start_entity="s")
        self.assertEqual(score["RTED"], 0.)
        self.assertEqual(score["PED"], 0.)

    def test_directed_ignores_direction_column(self):
        path = [("s", "r", "a")]
        self.assertEqual(score_path_fidelity(path, path, start_entity="s",
                         reference_directions=["<-"])["RTED"], 0.)


if __name__ == "__main__":
    unittest.main()
