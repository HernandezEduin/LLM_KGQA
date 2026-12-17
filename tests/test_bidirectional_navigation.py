"""Regression tests for canonical bidirectional KG navigation."""
import unittest

from utils.graph_utils import Grapher, action_destination, build_outgoing_index, path_terminal_entity
from utils.kgqa_navigation_utils import get_gold_candidate_paths, is_executable_gold_path, validate_executed_path
from utils.kgqa_navigation_metrics import score_path_fidelity
from utils.action_selection import select_options


class BidirectionalNavigationTests(unittest.TestCase):
    def setUp(self):
        self.path = [('b', 'r1', 'a'), ('b', 'r2', 'c'), ('d', 'r3', 'c')]
        self.graph = set(self.path) | {('a', 'self', 'a')}
        self.index = build_outgoing_index(self.graph, bidirectional=True)

    def test_index_and_transition(self):
        self.assertEqual(build_outgoing_index(self.graph)['a'], [('a', 'self', 'a')])
        self.assertIn(self.path[0], self.index['a'])
        self.assertIn(self.path[0], self.index['b'])
        self.assertEqual(self.index['a'].count(('a', 'self', 'a')), 1)
        self.assertEqual(path_terminal_entity('a', self.path, True), 'd')
        with self.assertRaises(ValueError):
            action_destination('a', self.path[0])
        with self.assertRaises(ValueError):
            action_destination('z', self.path[0], True)

    def test_canonical_path_validation_and_fidelity(self):
        self.assertTrue(validate_executed_path(self.path, 'a', 'd', self.graph, True)['valid'])
        self.assertFalse(validate_executed_path(self.path, 'a', 'd', self.graph)['valid'])
        self.assertFalse(validate_executed_path([('a', 'r1', 'b')], 'a', 'b', self.graph, True)['valid'])
        self.assertFalse(validate_executed_path(self.path, 'a', 'c', self.graph, True)['valid'])
        score = score_path_fidelity(self.path, self.path)
        self.assertEqual((score['PED'], score['RED'], score['F1_SG'], score['F1_REL']), (0, 0, 1, 1))

    def test_gold_path_uses_actual_terminal(self):
        row = {'Source-Entity': 'a', 'Answer-Entity': '["d"]', 'Path': repr([self.path])}
        self.assertEqual(get_gold_candidate_paths(row, {}, True), [self.path])
        self.assertTrue(is_executable_gold_path('a', self.path, self.index, True))
        self.assertFalse(is_executable_gold_path('a', self.path, self.index))

    def test_directional_relation_reconstruction(self):
        grapher = Grapher(self.graph, bidirectional=True)
        self.assertEqual(grapher.find_paths_by_relation_chain('a', ['r1', 'r2', 'r3'], {'d'}, ['<-', '->', '<-']), [self.path])
        self.assertEqual(grapher.find_paths_by_relation_chain('a', ['r1', 'r2', 'r3'], {'d'}, ['->', '->', '<-']), [])

    def test_question_aware_ranking_uses_other_endpoint(self):
        actions = [('other', 'r', 'a'), ('target', 'r', 'a')]
        selected = select_options(actions, 1, 'question-aware', question='target', seed=42, step=1, option_kind='tuple_action', current_entity='a', entity_title={}, relation_title={})
        self.assertEqual(selected, [(1, actions[1])])


if __name__ == '__main__':
    unittest.main()
