"""Invented supervised pairs and scalar AdamW checks with no model dependencies."""

import math
import unittest
from fractions import Fraction

import numpy as np

from scripts.toy_reference import adamw_step, reference_window


class WindowReferenceTests(unittest.TestCase):
    def test_all_entries_against_finite_differences(self):
        rng = np.random.default_rng(17)
        embedding, base, a, b = (
            rng.normal(0, 0.2, size=shape) for shape in ((5, 64), (5, 64), (64, 2), (2, 5))
        )
        rows = [([1, 3, 1], [3, 2, 0], Fraction(2, 9)), ([4], [2], Fraction(2, 3))]
        originals = [x.copy() for x in (embedding, base, a, b)]
        loss, gradients = reference_window(embedding, base, a, b, iter(rows), scale=1.5)
        for x, original in zip((embedding, base, a, b), originals, strict=True):
            np.testing.assert_array_equal(x, original)

        def objective(left, right):
            # Merge the projection first and evaluate log probabilities one at a time.
            scores = embedding @ (base.T + 1.5 * left @ right)
            total = 0.0
            for previous, targets, coefficient in rows:
                terms = []
                for i, j in zip(previous, targets, strict=True):
                    terms.append(math.log(math.fsum(math.exp(v) for v in scores[i]))
                                 - scores[i, j])
                total += float(coefficient) * math.fsum(terms) / len(terms)
            return total

        self.assertAlmostEqual(loss, objective(a, b), places=13)
        h = 1e-5
        for key, array in (("lora_a", a), ("lora_b", b)):
            numerical = np.empty_like(array)
            for index in np.ndindex(array.shape):
                step = np.zeros_like(array)
                step[index] = h
                if key == "lora_a":
                    delta = objective(a + step, b) - objective(a - step, b)
                else:
                    delta = objective(a, b + step) - objective(a, b - step)
                numerical[index] = delta / (2 * h)
            self.assertEqual(gradients[key].dtype, np.float64)
            np.testing.assert_allclose(gradients[key], numerical, rtol=1e-7, atol=1e-9)

    def test_extreme_scores_zero_b_and_unequal_lengths(self):
        embedding = np.zeros((2, 64), dtype=np.float32)
        base, a, b = np.zeros_like(embedding), np.zeros((64, 1)), np.zeros((1, 2))
        embedding[0, 0], a[0, 0] = 1, 3
        base[:, 0] = (1000, -1000)
        rows = [([0, 0], [0, 1], Fraction(2, 3)), ([0], [1], Fraction(3, 4))]
        loss, gradients = reference_window(embedding, base, a, b, rows, scale=2)
        self.assertAlmostEqual(loss, 1000 * 2 / 3 + 2000 * 3 / 4)
        np.testing.assert_array_equal(gradients["lora_a"], np.zeros_like(a))
        np.testing.assert_allclose(gradients["lora_b"], [[6.5, -6.5]], atol=1e-14)

    def test_invalid_ids_coefficients_and_nonfinite_inputs(self):
        matrix = np.zeros((2, 64))
        a, b = np.zeros((64, 1)), np.zeros((1, 2))
        for rows in ([], [([], [], 1)], [([0], [1, 0], 1)], [([-1], [1], 1)],
                     [([0], [2], 1)], [([0.0], [1], 1)], [([0], [1], 0)],
                     [([0], [1], -1)], [([0], [1], np.inf)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                reference_window(matrix, matrix, a, b, rows, scale=2)
        with self.assertRaises(ValueError):
            reference_window(matrix, matrix, a, b + np.nan, [([0], [1], 1)], scale=2)


class AdamWReferenceTests(unittest.TestCase):
    settings = dict(learning_rate=1 / 8, betas=(1 / 2, 3 / 4), eps=1, weight_decay=1 / 2)

    def test_two_steps_exact_binary_fractions_and_unchanged_inputs(self):
        parameters = {"lora_a": np.array([[2.0]]), "lora_b": np.array([[-4.0]])}
        gradients = {"lora_a": np.array([[2.0]]), "lora_b": np.array([[-2.0]])}
        first, state = adamw_step(parameters, gradients, None, **self.settings)
        second, next_state = adamw_step(first, {k: np.ones((1, 1)) for k in first},
                                        state, **self.settings)
        # First m = ±1, v = 1, so decay multiplies by 15/16 and Adam takes ∓1/16.
        for key, initial, grad, after_one, after_two, final_m in (
            ("lora_a", 2, 2, 29 / 16, 419 / 256, 1),
            ("lora_b", -4, -2, -59 / 16, -885 / 256, 0),
        ):
            with self.subTest(key=key):
                self.assertEqual(parameters[key].item(), initial)
                self.assertEqual(gradients[key].item(), grad)
                self.assertEqual(first[key].item(), after_one)
                self.assertEqual(state[key]["m"].item(), grad / 2)
                self.assertEqual(state[key]["v"].item(), 1)
                self.assertEqual(second[key].item(), after_two)
                self.assertEqual(next_state[key]["m"].item(), final_m)
                self.assertEqual(next_state[key]["v"].item(), 1)
                self.assertFalse(np.shares_memory(first[key], second[key]))

    def test_invalid_state_and_nonfinite_gradients(self):
        p = {k: np.zeros((1, 1)) for k in ("lora_a", "lora_b")}
        for bad in (np.array([[np.nan]]), np.array([[np.inf]]), np.ones((1, 2))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                adamw_step(p, p | {"lora_a": bad}, None, **self.settings)
        bad_state = {k: {"m": p[k], "v": p[k] - 1} for k in p}
        with self.assertRaises(ValueError):
            adamw_step(p, p, bad_state, **self.settings)
