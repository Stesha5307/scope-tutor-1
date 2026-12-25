"""Exact, model-free checks of the full-pass accumulation plan."""

import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

from training.batches import Turn
from training.weighted_loss import plan_windows, weighted_arrays, window_sizes


# Five, three and one eligible replies. The last reply would be alone after 8.
TURNS = tuple(
    Turn(group, record, depth, 100 + 25 * depth, 2 * depth, False)
    for group, record, count in (("A", "a", 5), ("B", "b", 3), ("C", "c", 1))
    for depth in range(1, count + 1)
)
# Invented per-example mean teacher losses, independent of placement in a window.
LOSSES = dict(zip(TURNS, range(1, 10), strict=True))


def window_sums(windows):
    return tuple(sum(item.coefficient * LOSSES[item.turn] for item in window)
                 for window in windows)


class WindowSizeTests(unittest.TestCase):
    def test_balance_without_dropping_or_repeating_a_tail(self):
        for n, capacity, expected in (
            (1, 8, (1,)), (3, 1, (1, 1, 1)), (7, 8, (7,)), (8, 8, (8,)),
            (9, 8, (5, 4)), (14, 8, (7, 7)), (16, 8, (8, 8)),
            (17, 8, (6, 6, 5)), (8985, 8, (8,) * 1117 + (7,) * 7),
        ):
            with self.subTest(n=n, capacity=capacity):
                self.assertEqual(window_sizes(n, capacity), expected)

    def test_require_positive_integer_counts(self):
        for invalid in (0, -1, True, False, 2.0, "8", None):
            for n, capacity in ((invalid, 8), (9, invalid)):
                with self.subTest(n=n, capacity=capacity), self.assertRaises(ValueError):
                    window_sizes(n, capacity)


class WindowPlanTests(unittest.TestCase):
    def test_mismatched_turn_binding_fails_before_creating_gpu_arrays(self):
        item = plan_windows(TURNS, policy="group", capacity=8)[0][0]
        batch = Mock(turns=(item.turn,))
        for bad in ((), (replace(item, turn=TURNS[-1]),),
                    (replace(item, turn=replace(item.turn, length=17)),),
                    (replace(item, coefficient=Fraction(0)),),
                    (replace(item, coefficient=1.0),)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                weighted_arrays(batch, bad)
        batch.arrays.assert_not_called()

    def test_naive_eight_plus_one_means_distort_the_objective(self):
        alone = LOSSES[TURNS[-1]]
        first = sum(LOSSES[t] for t in TURNS[:-1]) / 8
        self.assertEqual((first + alone) / 2, 6.75)
        self.assertEqual((8 * first + alone) / 9, 5)

    def test_group_objective_is_mean_of_weighted_sums(self):
        windows = plan_windows(TURNS, policy="group", capacity=8)
        self.assertIsInstance(windows, tuple)
        self.assertTrue(all(isinstance(window, tuple) for window in windows))
        self.assertEqual(tuple(map(len, windows)), (5, 4))
        items = tuple(item for window in windows for item in window)
        self.assertEqual(tuple(item.turn for item in items), TURNS)
        self.assertTrue(all(isinstance(item.coefficient, Fraction) for item in items))
        self.assertEqual(tuple(item.coefficient for item in items),
                         (Fraction(2, 15),) * 5 + (Fraction(2, 9),) * 3 + (Fraction(2, 3),))
        # The three independent group means are 3, 7 and 9.
        totals = window_sums(windows)
        self.assertEqual(totals, (2, Fraction(32, 3)))
        self.assertEqual(sum(totals) / len(windows), Fraction(19, 3))

        # Averaging N*p_i-scaled losses separately over 5 and 4 would bias the pass.
        factors = {"A": Fraction(3, 5), "B": Fraction(1), "C": Fraction(3)}
        naive = sum(sum(factors[i.turn.group_id] * LOSSES[i.turn] for i in window)
                    / len(window) for window in windows) / len(windows)
        self.assertEqual(naive, Fraction(69, 10))
        self.assertNotEqual(naive, sum(totals) / len(windows))

    def test_permutation_moves_coefficients_with_turns(self):
        order = (8, 3, 6, 0, 2, 7, 5, 4, 1)
        windows = plan_windows(TURNS, policy="group", capacity=8, order=order)
        self.assertEqual(tuple(map(len, windows)), (5, 4))
        items = tuple(item for window in windows for item in window)
        self.assertEqual(tuple(item.turn for item in items), tuple(TURNS[i] for i in order))
        expected = {"A": Fraction(2, 15), "B": Fraction(2, 9), "C": Fraction(2, 3)}
        for item in items:
            self.assertEqual(item.coefficient, expected[item.turn.group_id])
        self.assertEqual(sum(window_sums(windows)) / len(windows), Fraction(19, 3))

    def test_turn_policy_keeps_constant_weight_across_unequal_windows(self):
        windows = plan_windows(TURNS, policy="turn", capacity=8)
        self.assertEqual(tuple(map(len, windows)), (5, 4))
        for window in windows:
            for item in window:
                self.assertEqual(item.coefficient, Fraction(2, 9))
        self.assertEqual(sum(window_sums(windows)) / len(windows), 5)
        naive = (Fraction(15, 5) + Fraction(30, 4)) / 2
        self.assertNotEqual(naive, 5)

    def test_exact_division_reduces_to_usual_accumulation(self):
        for policy, expected in (
            ("turn", (Fraction(1, 3),) * 9),
            ("group", (Fraction(1, 5),) * 5 + (Fraction(1, 3),) * 3 + (Fraction(1),)),
        ):
            with self.subTest(policy=policy):
                windows = plan_windows(TURNS, policy=policy, capacity=3)
                self.assertEqual(tuple(map(len, windows)), (3, 3, 3))
                self.assertEqual(tuple(item.coefficient for w in windows for item in w),
                                 expected)

    def test_one_window_uses_the_entire_objective(self):
        windows = plan_windows(TURNS, policy="group", capacity=12)
        self.assertEqual(window_sums(windows), (Fraction(19, 3),))

    def test_reject_incomplete_or_invalid_permutation(self):
        for order in ((), (0, 1), (0, 1, 1), (-1, 0, 1), (0, 1, 3),
                      (0, True, 2), (0, 1, 2, 3)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                plan_windows(TURNS[:3], policy="group", capacity=2, order=order)

    def test_reject_invalid_population_policy_or_capacity(self):
        first = TURNS[0]
        for turns in ((), (first, first), (TURNS[1],), (replace(first, excluded=True),),
                      (replace(first, depth=True),), (first, replace(TURNS[1], group_id="B"))):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                plan_windows(turns, policy="group", capacity=8)
        with self.assertRaises(ValueError):
            plan_windows(TURNS, policy="unknown", capacity=8)
        with self.assertRaises(ValueError):
            plan_windows(TURNS, policy="group", capacity=True)
