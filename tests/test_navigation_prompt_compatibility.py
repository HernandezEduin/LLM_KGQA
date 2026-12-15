"""Ensure external default prompts render verbatim as before extraction.

The expected strings below are the original Python templates from
105378c6cf63de7a4ec0d5ef3b8b3495260b6de9. Commented instructions are
intentionally not rendered.
"""

import unittest

from utils.navigation_prompt import NavigationPromptStyle


def original_tuple(
    question, start_entity_str, current_entity_str, step, max_steps,
    history_str, actions_str, evidence_scope, demonstrations_str,
    actual_question_header, selected_action_prompt, bidirectional,
):
    template = (
        "You are navigating a knowledge graph to answer a question.\n\n"

        "At each step, make up to two decisions:\n"
        "1. Select at most one of the available actions to move to its destination entity.\n"
        "2. Decide whether to stop navigating.\n\n"

        "Rules:\n"
        "- If you choose an action, it must be the integer ID of exactly one listed action.\n"
        "- Do not invent actions, relations, or entities.\n"
        + ("- Actions keep the original (head, relation, tail) direction. Move to the other endpoint, as indicated by the traversal direction and destination.\n" if bidirectional else "")
        +
        "- Set \"stop\" to true when the current entity, or the destination entity of the "
        "selected action, answers the question based on the traversed path.\n"
        "- If \"stop\" is true, the terminal entity will be treated as the final answer: "
        "the destination entity if an action is selected, otherwise the current entity.\n"
        "- You may stop without selecting an action if the current entity already answers the question.\n"
        "- Otherwise, select the action that best continues the reasoning path and set \"stop\" to false.\n"
        "- Resolve every relationship phrase in the question from the start entity outward; do not skip a "
        "modifier just because a nearby entity seems plausible.\n"
        "- Do not stop at an intermediate entity that answers only part of the question.\n"
        "- If the current entity or selected destination fully answers the question, stop there immediately; "
        # "do not move onward to occupation, instance of, subclass of, family name, description source, "
        # "category, or other metadata unless the question asks for that.\n"
        # "- Prefer actions whose relation label resolves the next unmet phrase in the question; avoid generic "
        # "metadata actions unless they are directly requested.\n"
        f"- Base your decision only on the {evidence_scope}.\n\n"

        "Return exactly one JSON object and NOTHING ELSE.\n"
        "Move and continue: {\"action\": 0, \"stop\": false}\n"
        "Move and stop: {\"action\": 0, \"stop\": true}\n"
        "Stop at current entity: {\"action\": null, \"stop\": true}\n\n"

        f"{demonstrations_str}"
        f"{actual_question_header}"
        f"Question: {question}\n"
        f"Start entity: {start_entity_str}\n"
        f"Current entity: {current_entity_str}\n"
        f"Step: {step} / {max_steps}\n\n"

        "Traversed path:\n"
        f"{history_str}\n\n"

        "Available actions:\n"
        f"{actions_str}\n"
        f"{selected_action_prompt}"
    )
    return template


def original_relation(
    question, start_entity_str, current_entity_str, step, max_steps,
    history_str, relations_str, evidence_scope,
):
    template = (
        "You are navigating a knowledge graph to answer a question.\n\n"
        "This is the relation-selection stage. Choose one available relation to continue, "
        "or stop at the current entity if it already answers the question.\n\n"
        "Rules:\n"
        "- If you choose a relation, it must be the integer ID of exactly one listed relation.\n"
        "- Do not invent relations or entities.\n"
        "- Set \"stop\" to true only when the current entity fully answers the question.\n"
        "- Do not stop at an intermediate entity that answers only part of the question.\n"
        "- Resolve every relationship phrase in the question from the start entity outward; do not skip a "
        "modifier just because a nearby entity seems plausible.\n"
        "- If you select a relation, set \"stop\" to false; the controller will then ask for a destination entity.\n"
        "- Prefer a relation that resolves the next unmet phrase in the question; avoid generic metadata "
        "relations unless they are directly requested.\n"
        f"- Base your decision only on the {evidence_scope}.\n\n"
        "Return exactly one JSON object and nothing else.\n"
        "Select relation: {\"relation\": 0, \"stop\": false}\n"
        "Stop at current entity: {\"relation\": null, \"stop\": true}\n\n"
        f"Question: {question}\n"
        f"Start entity: {start_entity_str}\n"
        f"Current entity: {current_entity_str}\n"
        f"Step: {step} / {max_steps}\n\n"
        "Traversed path:\n"
        f"{history_str}\n\n"
        "Available relations:\n"
        f"{relations_str}\n"
    )
    return template


class NavigationPromptCompatibilityTests(unittest.TestCase):
    def test_tuple_matches_original(self):
        style = NavigationPromptStyle()
        for bidirectional in (False, True):
            for include_history in (False, True):
                for has_demonstrations in (False, True):
                    with self.subTest(bidirectional=bidirectional,
                                      history=include_history,
                                      demonstrations=has_demonstrations):
                        values = dict(
                            question="Who is the answer?",
                            start_entity_str="Source (s)",
                            current_entity_str="Current (c)",
                            step=2, max_steps=5,
                            history_str="  0. (s, r, c)" if include_history else "  (not shown)",
                            actions_str="  [0]. (c, r, a)",
                            evidence_scope=(
                                "question, traversed path, current entity, and available actions"
                                if include_history else
                                "question, start entity, current entity, and available actions"
                            ),
                            demonstrations_str=(
                                "[DEMONSTRATIONS]\n\n====================\n\n"
                                if has_demonstrations else ""
                            ),
                            actual_question_header="[ACTUAL TEST QUESTION]\n" if has_demonstrations else "",
                            selected_action_prompt="\n\nSelected Action:\n" if has_demonstrations else "",
                        )
                        direction_rule = (
                            "- Actions keep the original (head, relation, tail) direction. "
                            "Move to the other endpoint, as indicated by the traversal direction and destination.\n"
                            if bidirectional else ""
                        )
                        self.assertEqual(
                            style.render("tuple", direction_rule=direction_rule, **values),
                            original_tuple(bidirectional=bidirectional, **values),
                        )

    def test_relation_matches_original(self):
        style = NavigationPromptStyle()
        for include_history in (False, True):
            with self.subTest(history=include_history):
                values = dict(
                    question="Who is the answer?",
                    start_entity_str="Source (s)",
                    current_entity_str="Current (c)",
                    step=2, max_steps=5,
                    history_str="  0. (s, r, c)" if include_history else "  (not shown)",
                    relations_str="  [0]. r [1 destination(s)]",
                    evidence_scope=(
                        "question, traversed path, current entity, and available relations"
                        if include_history else
                        "question, start entity, current entity, and available relations"
                    ),
                )
                self.assertEqual(style.render("relation", **values), original_relation(**values))


if __name__ == "__main__":
    unittest.main()
