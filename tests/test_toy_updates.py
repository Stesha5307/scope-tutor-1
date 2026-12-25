"""Model-free checks for the toy experiment's schedule and independent labels."""

import unittest
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np

from scripts.check_toy_updates import compare, error, fingerprint, reference_rows, schedule
from training.batches import Turn
from training.examples import Example


def population(sizes):
    return tuple(Turn(g, "record-" + g, i, 7, 2, False)
                 for g, count in sizes.items() for i in range(1, count + 1))


class SimulationTests(unittest.TestCase):
    def test_schedules_cover_each_pass_exactly_once(self):
        for sizes, planned in (({"a": 3, "b": 5}, [8] * 4),
                               ({"a": 3, "b": 5, "c": 1}, [5, 4, 5, 4])):
            turns = population(sizes)
            for policy in ("turn", "group"):
                windows = list(schedule(turns, policy))
                self.assertEqual([len(w) for w in windows], planned)
                self.assertEqual(windows, list(schedule(turns, policy)))
                per_pass = 1 if len(turns) == 8 else 2
                for i in range(0, 4, per_pass):
                    rows = [item for w in windows[i:i+per_pass] for item in w]
                    self.assertEqual(Counter(r.turn for r in rows), Counter(turns))
                    self.assertEqual(sum(r.coefficient for r in rows), per_pass)
                    if policy == "group":
                        for g in sizes:
                            self.assertEqual(sum(r.coefficient for r in rows if r.turn.group_id == g),
                                             Fraction(per_pass, len(sizes)))

    def test_independent_labels_start_at_last_prefix_token_and_end_before_suffix(self):
        sizes = {"a": 3, "b": 5, "c": 1}
        turns = population(sizes)
        item = next(schedule(turns, "group"))[0]
        examples = {item.turn: Example((88, 5, 77), (5, 42), (5, 101))}
        index = {77: 0, 5: 1, 42: 2}
        row, = reference_rows([item], sizes, "group", examples, index)
        self.assertEqual(row, ([0, 1], [1, 2], item.coefficient))
        wrong = replace(item, coefficient=2 * item.coefficient)
        with self.assertRaises(ValueError):
            list(reference_rows([wrong], sizes, "group", examples, index))

    def test_no_broadcast_or_silent_nonfinite_results(self):
        self.assertEqual(error([1.0], [1.0]), 0)
        for bad in (np.nan, np.inf, 1.1, [1], []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                error(bad, 1)
        with self.assertRaises(ValueError):
            compare({"a": 1, "b": 0}, {"a": 1})

    def test_saved_tensor_fingerprint_checks_values_names_shapes_and_types(self):
        x = np.array([1, 2], dtype=np.float32)
        reference = fingerprint({"a": x})
        self.assertEqual(reference, fingerprint({"a": x.copy()}))
        for change in ({"b": x}, {"a": x + 1}, {"a": x.reshape(1, 2)},
                       {"a": x.view(np.uint32)}):
            self.assertNotEqual(reference, fingerprint(change))
