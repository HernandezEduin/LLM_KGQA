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

    def test_red_uses_every_reference_relation_chain(self):
        first = [("s", "r1", "a"), ("a", "r2", "b")]
        second = [("s", "p1", "x"), ("x", "p2", "b")]
        for explicit_chain in (None, ["r1", "r2"]):
            score = score_path_fidelity_against_references(
                second, [first, second], explicit_chain, start_entity="s",
            )
            self.assertEqual((score["PED"], score["RTED"], score["RED"]), (0., 0., 0.))
            self.assertEqual(score["F1_REL"], 1.)

    def test_relation_only_reference_can_improve_red(self):
        path = [("s", "r", "a")]
        pred = [("s", "p", "b")]
        score = score_path_fidelity_against_references(pred, [path], ["p"], start_entity="s")
        self.assertEqual((score["PED"], score["RTED"], score["RED"]), (1., 1., 0.))

    def test_canonical_ped_can_be_smaller_than_bidirectional_rted(self):
        gold = [("s", "p", "a"), ("a", "r", "b")]
        pred = [("s", "p", "b"), ("a", "r", "b")]
        alternate = [("s", "q", "x"), ("x", "k", "b")]
        score = score_path_fidelity_against_references(
            pred, [gold, alternate], start_entity="s", bidirectional=True,
            reference_directions=["->", "->"],
        )
        self.assertEqual((score["PED"], score["RTED"], score["RED"]), (1., 2., 0.))

    def test_navigation_runner_uses_path_and_annotated_relation_chains(self):
        from kgqa_navigation import score_path_against_references

        path = [("a", "r", "s"), ("a", "p", "b")]
        score = score_path_against_references(
            iter(path), [path], [["unrelated", "chain"]], start_entity="s",
            bidirectional=True, reference_directions=["<-", "->"],
        )
        self.assertEqual((score["PED"], score["RTED"], score["RED"]), (0., 0., 0.))

    def test_tog_reference_data_supports_bidirectional_multi_paths(self):
        from kgqa_tog import reference_data
        from utils.graph_utils import Grapher

        path = [("a", "r", "s"), ("a", "p", "b")]
        graph = Grapher(set(path) | {("s", "r", "x"), ("x", "p", "b")}, bidirectional=True)
        row = {"Source-Entity": "s", "Rel-Key": '["r", "p"]',
               "Direction": '["<-", "->"]', "Multi-Paths": repr([[path]])}
        self.assertEqual(reference_data(row, graph, {"b"}), ([path], ["r", "p"], "dataset_paths"))
        row.pop("Multi-Paths")
        self.assertEqual(reference_data(row, graph, {"b"}), ([path], ["r", "p"], "lazy_relation_chain"))

    def test_directed_ignores_direction_column(self):
        path = [("s", "r", "a")]
        self.assertEqual(score_path_fidelity(path, path, start_entity="s",
                         reference_directions=["<-"])["RTED"], 0.)


if __name__ == "__main__":
    unittest.main()
