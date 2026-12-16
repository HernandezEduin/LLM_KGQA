"""Navigation behavior diagnostics for canonical navigation trajectories."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from utils.graph_utils import build_outgoing_index
from utils.kgqa_navigation_metrics import (
    NAVIGATION_BEHAVIOR_METRICS, STOPPING_METRICS,
    aggregate_answer_metrics, score_navigation_behavior, score_stopping_behavior,
)


class NavigationBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.first = ("a", "r1", "s")
        self.second = ("a", "r2", "b")
        self.third = ("b", "r3", "c")
        self.graph = {self.first, self.second, self.third}
        self.index = build_outgoing_index(self.graph, bidirectional=True)

    def score(self, path, final, answers=("b",), reason="llm_stop", index=None, bidirectional=True):
        return score_navigation_behavior(
            "s", path, final, answers, self.index if index is None else index,
            reason, bidirectional,
        )

    def test_correct_and_passed(self):
        correct = self.score([self.first, self.second], "b")
        self.assertEqual(correct, {"answer_within_path": 1., "answer_passed": 0.,
                                   "answer_one_hop_away": 0., "remaining_gap": 0.,
                                   "premature_stop": 0.})
        passed = self.score([self.first, self.second, self.third], "c")
        self.assertEqual(passed, {"answer_within_path": 1., "answer_passed": 1.,
                                  "answer_one_hop_away": 0., "remaining_gap": 0.,
                                   "premature_stop": 0.})

    def test_explicit_vs_automatic_stop(self):
        early = self.score([self.first], "a")
        self.assertEqual(early["answer_within_path"], 0.)
        self.assertEqual(early["answer_one_hop_away"], 1.)
        self.assertEqual(early["premature_stop"], 1.)
        self.assertEqual(early["remaining_gap"], 0.)
        automatic = self.score([self.first], "a", reason="max_steps")
        self.assertEqual(automatic["answer_one_hop_away"], 1.)
        self.assertEqual(automatic["premature_stop"], 0.)
        self.assertEqual(automatic["remaining_gap"], 0.)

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
        self.assertEqual(score["remaining_gap"], 1.)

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
        self.assertIsNone(missing["remaining_gap"])
        inconsistent = self.score([self.first], "c")
        self.assertIsNone(inconsistent["remaining_gap"])
        self.assertIsNone(self.score([], None)["remaining_gap"])
        self.assertTrue(all(value is None for value in self.score([self.third], "c").values()))
        self.assertTrue(all(value is None for value in self.score([], "s", answers=()).values()))

    def test_complete_episode_decomposition(self):
        correct = self.score([self.first, self.second], "b")
        passed = self.score([self.first, self.second, self.third], "c")
        one_hop = self.score([self.first], "a")
        gap = self.score([], "s")
        self.assertEqual(gap["remaining_gap"], 1.)
        for score, hit in ((correct, 1.), (passed, 0.), (one_hop, 0.), (gap, 0.)):
            with self.subTest(score=score):
                self.assertEqual(score["answer_within_path"], hit + score["answer_passed"])
                self.assertEqual(score["answer_within_path"]
                                 + score["answer_one_hop_away"]
                                 + score["remaining_gap"], 1.)
                self.assertEqual(hit + score["answer_passed"]
                                 + score["answer_one_hop_away"]
                                 + score["remaining_gap"], 1.)
        result = aggregate_answer_metrics([correct, passed, one_hop, gap])
        self.assertEqual(result["remaining_gap"], .25)
        self.assertEqual(result["remaining_gap_count"], 1)
        self.assertEqual(result["remaining_gap_support"], 4)
        self.assertEqual(result["answer_within_path"] + result["answer_one_hop_away"]
                         + result["remaining_gap"], 1.)

    def test_legacy_names(self):
        self.assertIs(score_stopping_behavior, score_navigation_behavior)
        self.assertIs(STOPPING_METRICS, NAVIGATION_BEHAVIOR_METRICS)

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
        self.assertEqual(result["remaining_gap"], 0.)
        self.assertEqual(result["remaining_gap_count"], 0)
        self.assertEqual(result["remaining_gap_support"], 3)
        self.assertEqual(result["answer_within_path_support"], 4)


class NavigationBehaviorCompilerTests(unittest.TestCase):
    def test_remaining_gap_csv_and_legacy_results(self):
        compiler = Path(__file__).resolve().parents[1] / "analysis" / "compile_navigation_results.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "example" / "mock"
            model_dir.mkdir(parents=True)
            config = {"dataset": "example", "model": "mock", "prompting_approach": "zero-shot"}
            base_stats = {"Hits1": .5, "answer_within_path": .5, "answer_one_hop_away": .25}
            new_stats = dict(base_stats, remaining_gap=.25, remaining_gap_count=1,
                             remaining_gap_support=4)
            for name, metrics in (("new.json", new_stats), ("legacy.json", base_stats)):
                payload = {
                    "config": config,
                    "statistics": {
                        "overall": {"final_entity": metrics},
                        "2": {"final_entity": metrics},
                    },
                }
                (model_dir / name).write_text(json.dumps(payload))
            output = root / "compiled.csv"
            subprocess.run(
                [sys.executable, str(compiler), "--dataset", "example",
                 "--results-root", str(root), "--output", str(output)],
                check=True, capture_output=True, text=True,
            )
            with output.open(newline="") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 4)
            for row in table:
                if row["Source"] == "new.json":
                    self.assertEqual(row["remaining_gap"], "0.25")
                    self.assertEqual(row["remaining_gap_count"], "1")
                    self.assertEqual(row["remaining_gap_support"], "4")
                else:
                    self.assertEqual(row["remaining_gap"], "")
                    self.assertEqual(row["remaining_gap_count"], "")
                    self.assertEqual(row["remaining_gap_support"], "")


if __name__ == "__main__":
    unittest.main()
