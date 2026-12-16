"""Stopping diagnostics for canonical navigation trajectories."""
import unittest
from utils.graph_utils import build_outgoing_index
from utils.kgqa_navigation_metrics import aggregate_answer_metrics, score_stopping_behavior


class NavigationStoppingTests(unittest.TestCase):
    def setUp(self):
        self.first = ("a", "r1", "s")
        self.second = ("a", "r2", "b")
        self.third = ("b", "r3", "c")
        self.graph = {self.first, self.second, self.third}
        self.index = build_outgoing_index(self.graph, bidirectional=True)

    def score(self, path, final, answers=("b",), reason="llm_stop", index=None, bidirectional=True):
        return score_stopping_behavior(
            "s", path, final, answers, self.index if index is None else index,
            reason, bidirectional,
        )

    def test_correct_and_passed(self):
        correct = self.score([self.first, self.second], "b")
        self.assertEqual(correct, {"answer_within_path": 1., "answer_passed": 0.,
                                   "answer_one_hop_away": 0., "premature_stop": 0.})
        passed = self.score([self.first, self.second, self.third], "c")
        self.assertEqual(passed, {"answer_within_path": 1., "answer_passed": 1.,
                                  "answer_one_hop_away": 0., "premature_stop": 0.})

    def test_explicit_vs_automatic_stop(self):
        early = self.score([self.first], "a")
        self.assertEqual(early["answer_within_path"], 0.)
        self.assertEqual(early["answer_one_hop_away"], 1.)
        self.assertEqual(early["premature_stop"], 1.)
        automatic = self.score([self.first], "a", reason="max_steps")
        self.assertEqual(automatic["answer_one_hop_away"], 1.)
        self.assertEqual(automatic["premature_stop"], 0.)

    def test_return_and_multiple_answers(self):
        returned = self.score([self.first, self.second, self.third, self.third], "b")
        self.assertEqual(returned["answer_passed"], 0.)
        multi = self.score([self.first, self.second, self.third], "c", answers=("b", "c"))
        self.assertEqual(multi["answer_passed"], 0.)
        self.assertEqual(self.score([], "s", answers=("s",))["answer_within_path"], 1.)

    def test_visited_any_answer_excludes_one_hop_away(self):
        # Another valid answer is adjacent to the incorrect terminal entity,
        # but a different valid answer was already visited.
        additional = ("c", "r4", "d")
        index = build_outgoing_index(self.graph | {additional}, True)
        score = self.score([self.first, self.second, self.third], "c",
                           answers=("b", "d"), index=index)
        self.assertEqual(score["answer_passed"], 1.)
        self.assertEqual(score["answer_one_hop_away"], 0.)
        self.assertEqual(score["premature_stop"], 0.)

        # The starting entity also counts as a visited valid answer.
        score = self.score([self.first], "a", answers=("s", "b"))
        self.assertEqual(score["answer_passed"], 1.)
        self.assertEqual(score["answer_one_hop_away"], 0.)

    def test_one_hop_from_terminal_not_earlier_state(self):
        # A valid answer was adjacent to the source, not the terminal entity.
        index = build_outgoing_index(self.graph | {("s", "r4", "d")}, True)
        score = self.score([self.first], "a", answers=("d",), index=index)
        self.assertEqual(score["answer_within_path"], 0.)
        self.assertEqual(score["answer_one_hop_away"], 0.)

    def test_one_hop_before_max_action_truncation(self):
        # Under the first-action policy, the only answer-reaching edge is
        # omitted at max_actions=1. The metric sees the complete index.
        graph = {("s", "r1", "x"), ("s", "r2", "b")}
        index = build_outgoing_index(graph)
        self.assertEqual(index["s"][:1], [("s", "r1", "x")])
        score = self.score([], "s", index=index, bidirectional=False)
        self.assertEqual(score["answer_within_path"], 0.)
        self.assertEqual(score["answer_one_hop_away"], 1.)
        self.assertEqual(score["premature_stop"], 1.)

    def test_graph_scope_and_directionality(self):
        forward = build_outgoing_index(self.graph)
        self.assertEqual(self.score([], "s", answers=("a",), index=forward,
                                    bidirectional=False)["answer_one_hop_away"], 0.)
        self.assertEqual(self.score([], "s", answers=("a",))["answer_one_hop_away"], 1.)
        isolated = build_outgoing_index({self.first}, True)
        self.assertEqual(self.score([self.first], "a", index=isolated)["answer_one_hop_away"], 0.)

    def test_missing_and_invalid_trajectory(self):
        missing = self.score([self.first, self.second], None, reason="api_error")
        self.assertEqual(missing["answer_within_path"], 1.)
        self.assertIsNone(missing["answer_passed"])
        self.assertTrue(all(value is None for value in self.score([self.third], "c").values()))
        self.assertTrue(all(value is None for value in self.score([], "s", answers=()).values()))

    def test_aggregation(self):
        scores = [self.score([self.first], "a"), self.score([self.first, self.second], "b"),
                  self.score([self.first, self.second, self.third], "c"),
                  self.score([self.first, self.second], None, reason="api_error")]
        result = aggregate_answer_metrics(scores)
        self.assertAlmostEqual(result["answer_within_path"], 3 / 4)
        self.assertAlmostEqual(result["answer_one_hop_away"], 1 / 3)
        self.assertEqual(result["answer_one_hop_away_count"], 1)
        self.assertEqual(result["answer_one_hop_away_support"], 3)
        self.assertAlmostEqual(result["premature_stop"], 1 / 3)
        self.assertEqual(result["premature_stop_count"], 1)
        self.assertEqual(result["premature_stop_support"], 3)


if __name__ == "__main__":
    unittest.main()
