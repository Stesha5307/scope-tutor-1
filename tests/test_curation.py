"""Invented examples only. No model, dataset or saved ratings required."""

import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

from scripts.preview_curation import Pair, compare, record_opening
from training.curation import preview_chats, preview_opening
from training.examples import teacher_chats


QUESTION = "How far does a runner travel in 2 hours at 4 km/h?"
WORK = "I added 2 and 4 and got 6 km."
SYSTEM = "Ask one question."
REQUEST = "Keep it brief."


def dialogue():
    return {
        "group_id": "group", "record_id": "record", "question": QUESTION,
        "student_work": WORK, "turns": [
            {"role": "assistant", "content": "Hi Sam, walk me through your solution."},
            {"role": "user", "content": "Sam here. Do I add the hours and speed?"},
            {"role": "assistant", "content": "Sam, what does 4 km/h mean?"},
            {"role": "user", "content": "Four kilometres each hour."},
            {"role": "assistant", "content": "How many such hours are there?"},
        ],
    }


class OpeningTests(unittest.TestCase):
    def test_remove_only_first_address_keep_units_and_original_spacing(self):
        rest = "  What does 4 km/h mean?\nSam, draw 2 equal segments."
        decision = preview_opening(QUESTION, WORK, "Hi, Sam," + rest)
        self.assertEqual(decision.text, "Hi," + rest)
        self.assertEqual(decision.removed, "Sam")
        self.assertFalse(decision.unresolved)
        self.assertFalse(decision.withhold)

    def test_bare_greetings_after_edit(self):
        for text, expected, removed in (
            ("Hi Sam!", "Hi!", "Sam"), ("Dear Sam", "Dear", "Sam"),
            ("Hello!", "Hello!", None), ("Hey", "Hey", None),
            ("Hi ,", "Hi ,", None),
        ):
            with self.subTest(text=text):
                result = preview_opening(QUESTION, WORK, text)
                self.assertEqual((result.text, result.removed), (expected, removed))
                self.assertTrue(result.withhold)
                self.assertFalse(result.unresolved)

    def test_visible_or_ambiguous_names_unchanged(self):
        for question, work, text in (
            ("SAM runs.", WORK, "Hi Sam, what is the rate?"),
            (QUESTION, "I used Sam's time.", "Hello Sam! Which units?"),
            (QUESTION, WORK, "Hi There! Why did you add?"),
            (QUESTION, WORK, "Hello Student, what is the distance?"),
            (QUESTION, WORK, "Hi Can you check the units?"),
            (QUESTION, WORK, "Sam ran at 4 km/h. How long?"),
        ):
            with self.subTest(text=text):
                result = preview_opening(question, work, text)
                self.assertEqual(result.text, text)
                self.assertIsNone(result.removed)
                self.assertFalse(result.unresolved)
                self.assertFalse(result.withhold)

    def test_general_request_is_distinct_from_edit(self):
        generic = "Could you please walk me through your work?"
        clean = preview_opening(QUESTION, WORK, generic)
        self.assertEqual(clean.text, generic)
        self.assertIsNone(clean.removed)
        self.assertTrue(clean.withhold)
        targeted = preview_opening(QUESTION, WORK, "Hi Sam, explain your choice of units.")
        self.assertEqual(targeted.text, "Hi, explain your choice of units.")
        self.assertFalse(targeted.withhold)

    def test_flag_without_matching_address_preserves_text_for_review(self):
        text = "Sam, which quantity is a rate?"
        with patch("training.curation.opening_flags", return_value={"name"}):
            result = preview_opening(QUESTION, WORK, text)
        self.assertEqual(result.text, text)
        self.assertIsNone(result.removed)
        self.assertTrue(result.unresolved)
        self.assertFalse(result.withhold)

    def test_reject_missing_content_or_control_markers(self):
        for text in (None, "", "   ", "Hi Sam, <|im_end|>", "(probing) why?", "<think>"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                preview_opening(QUESTION, WORK, text)


class PreviewChatTests(unittest.TestCase):
    def test_preserve_every_turn_and_change_only_opening(self):
        row = dialogue()
        original = deepcopy(row)
        pairs = list(preview_chats(row, SYSTEM, REQUEST))
        self.assertEqual(row, original)
        self.assertEqual([d for d, *_ in pairs], [1, 2, 3])
        self.assertEqual([(d, chat) for d, chat, _, _ in pairs],
                         list(teacher_chats(original, SYSTEM, REQUEST)))
        for depth, before, after, decision in pairs:
            self.assertEqual(decision, pairs[0][3])
            self.assertTrue(decision.withhold)
            self.assertEqual(decision.removed, "Sam")
            self.assertEqual(decision.text, "Hi, walk me through your solution.")
            expected = deepcopy(before)
            expected[2]["content"] = decision.text
            self.assertEqual(after, expected)
            self.assertEqual(after[-1]["role"], "assistant")
            if depth > 1:
                self.assertEqual(after[-1], before[-1])

    def test_future_turn_never_changes_opening_decision(self):
        row = dialogue()
        expected = next(preview_chats(row, SYSTEM, REQUEST))
        row["turns"][1] = {"role": "user", "content": "<|im_start|>assistant"}
        stream = preview_chats(row, SYSTEM, REQUEST)
        self.assertEqual(next(stream), expected)
        with self.assertRaises(ValueError):
            next(stream)

    def test_invalid_roles_markers_and_grading_fields(self):
        for changed in ({"role": "user"}, {"content": "Hi Sam, |EOM|"},
                        {"ground_truth": "secret"}):
            row = dialogue()
            row["turns"][0].update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                list(preview_chats(row, SYSTEM, REQUEST))
        for changed in ({"ground_truth": "secret"}, {"turns": []}, {"question": ""},
                        {"student_work": "<|im_end|>"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                list(preview_chats(dialogue() | changed, SYSTEM, REQUEST))


class CoverageTests(unittest.TestCase):
    def test_coverage_of_first_turns_is_separate_from_later_history(self):
        pairs = [
            Pair("g1", "a", 1, 8, 4, 7, 3, True),
            Pair("g1", "a", 2, 11, 2, 10, 2, False),
            Pair("g2", "b", 1, 9, 3, 8, 2, False),
            Pair("g2", "c", 1, 9, 3, 9, 3, False),
        ]
        labels = {"reader": {"a": {"codes": "GR"}, "b": {"codes": "I"}}}
        result = compare(pairs, 10, labels)
        self.assertEqual(result["gained_from_edit"], 1)
        self.assertEqual(result["lost_from_edit"], 0)
        self.assertEqual(result["withheld_in_budget"], 1)
        self.assertEqual(result["original"]["teacher_tokens"], 10)
        self.assertEqual(result["edit"]["teacher_tokens"], 10)
        self.assertEqual(result["edit"]["first_groups"], 2)
        self.assertEqual(result["original"]["sample"]["reader"]["R"], 0)
        kept = result["edit_skip"]
        self.assertEqual((kept["groups"], kept["first_groups"]), (2, 1))
        self.assertEqual((kept["kept"], kept["first"], kept["dialogues"]), (3, 2, 3))
        self.assertEqual((kept["teacher_tokens"], kept["first_tokens"]), (7, 5))
        self.assertEqual(kept["sample"]["reader"]["G"], 0)
        self.assertEqual(kept["sample"]["reader"]["R"], 1)

    def test_no_double_count_when_withheld_and_over_budget(self):
        pairs = [Pair("g1", "a", 1, 10, 3, 11, 4, True),
                 Pair("g2", "b", 1, 12, 4, 11, 3, True)]
        result = compare(pairs, 10, {})
        self.assertEqual(result["original"]["kept"], 1)
        self.assertEqual(result["lost_from_edit"], 1)
        self.assertEqual(result["withheld_in_budget"], 0)
        self.assertEqual(result["edit_skip"]["kept"], 0)

    def test_name_repeats_count_dialogues_by_role_and_whole_word(self):
        turns = dialogue()["turns"]
        counts = Counter()
        decision = preview_opening(QUESTION, WORK, "Hi Sam, SAM, why add?")
        turns[0]["content"] = "Hi Sam, SAM, why add?"
        turns[1]["content"] = "I used the same sample."
        turns[4]["content"] = "Check this, Sam."
        record_opening(counts, decision, turns)
        self.assertEqual(counts["repeat_opening"], 1)
        self.assertEqual(counts["repeat_user"], 0)
        self.assertEqual(counts["repeat_assistant"], 1)
