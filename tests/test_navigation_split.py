"""Regression tests for evaluation split selection."""
import unittest
import pandas as pd
from kgqa_navigation import select_evaluation_split


class NavigationSplitTests(unittest.TestCase):
    def test_exact_split_selection(self):
        frame = pd.DataFrame({"SplitLabel": ["train", "dev", "test", "validation", "dev"],
                              "Question": ["train", "d1", "test", "v1", "d2"]})
        self.assertEqual(select_evaluation_split(frame, "dev")["Question"].tolist(), ["d1", "d2"])
        self.assertEqual(select_evaluation_split(frame, "test")["Question"].tolist(), ["test"])
        self.assertEqual(select_evaluation_split(frame, "validation")["Question"].tolist(), ["v1"])
        with self.assertRaises(ValueError):
            select_evaluation_split(frame, "train")

    def test_missing_split(self):
        with self.assertRaisesRegex(ValueError, "available labels"):
            select_evaluation_split(pd.DataFrame({"SplitLabel": ["test"]}), "dev")
        with self.assertRaisesRegex(ValueError, "SplitLabel"):
            select_evaluation_split(pd.DataFrame({"Question": ["q"]}), "test")


if __name__ == "__main__":
    unittest.main()
