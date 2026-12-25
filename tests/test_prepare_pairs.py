"""No model, saved inputs or GPU access needed."""

import unittest
from collections import Counter
from unittest.mock import patch

from scripts import prepare_pairs as preview
from tests.test_teacher_pipeline import ByteTokenizer


class MatchedArithmetic(unittest.TestCase):
    def test_arithmetic_and_direction_balance(self):
        pairs = list(preview.pairs())
        self.assertEqual([correct for _, correct, _, _ in pairs],
                         [63, 26, 48, 12, 46, 37, 32, 17, 75, 39, 54, 33])
        for seed in (101, 102, 103):
            block = [(expr, wrong - correct) for expr, correct, wrong, s in pairs if s == seed]
            self.assertEqual({expr.split()[1] for expr, _ in block}, set("+-*/"))
            self.assertEqual(Counter(sign for _, sign in block), {-1: 2, 1: 2})

    def test_refuse_changed_units_place_or_inexact_division(self):
        for expr in ("89 / 5", "95 / 5"):
            block = (*preview.DESIGN[0][:-1], (expr, 1))
            block = ((block[0][0], -1), *block[1:])
            with self.assertRaisesRegex(ValueError, "units digit"):
                list(preview.pairs((block, *preview.DESIGN[1:])))

    def test_only_last_digit_changes_and_correctness_is_private(self):
        session = preview.planned()
        self.assertEqual(len({row["record_id"] for _, row, _ in session}), 24)
        for (n, wrong, s), (m, correct, t) in zip(session[::2], session[1::2], strict=True):
            self.assertEqual(set(wrong), {"record_id", "question", "student_work"})
            self.assertEqual(set(correct), set(wrong))
            self.assertEqual((n % 2, n + 1, s, wrong["question"]), (1, m, t, correct["question"]))
            a, b = wrong["student_work"], correct["student_work"]
            self.assertEqual(a[:-2], b[:-2])
            self.assertNotEqual(a[-2], b[-2])

    def test_require_unique_renderings_and_a_single_token_change(self):
        texts = {"plain": None, **preview.step_check.conditions()}
        self.assertEqual(preview.check_inputs(ByteTokenizer(), texts)["renderings"], 96)
        with self.assertRaisesRegex(ValueError, "distinct"):
            preview.check_inputs(ByteTokenizer(), texts | {"connect": texts["probe"]})
        with patch.object(preview, "render_ids", return_value=[1, 2]):
            with self.assertRaisesRegex(ValueError, "one changed"):
                preview.check_inputs(None, texts)
