"""Check the synthetic scoring task without model weights or practice data."""

from collections import Counter
from copy import deepcopy
from itertools import groupby
from unittest import TestCase

from evaluation.next_question import (EPS, NEUTRAL, analyze, cases, decision, first_mismatch,
                                      numbers)


def scores(fn):
    return [[[a, b] for a, b in fn(x)] for x in cases()]


class NextQuestion(TestCase):
    def test_crossed_cases(self):
        blocks = 0
        for _, group in groupby(cases(), key=lambda x: x["block"]):
            blocks += 1
            rows = list(group)
            actual = [r for r in rows if r["target"] is not None]
            self.assertEqual(len(actual), 4)
            self.assertEqual([r["student_work"] for r in rows if r["target"] is None],
                             [NEUTRAL, NEUTRAL])
            self.assertEqual(len({numbers(r["student_work"])[-1] for r in actual}), 1)
            for field in ("student_work", "question"):
                self.assertEqual(len({r[field] for r in actual}), 2)
                combinations = Counter((r[field], r["target"]) for r in actual)
                self.assertEqual(set(combinations.values()), {1})
            for item in actual:
                self.assertEqual(first_mismatch(item["question"], item["student_work"]), item["target"])
                a, b, claimed = numbers(item["student_work"])
                result = {"tickets": a + b, "books": a - b, "garden": a * b, "cards": a / b}
                self.assertEqual(result[item["family"]], claimed)
                self.assertEqual(item["hints"], actual[0]["hints"])
                for pair in item["hints"]:
                    self.assertEqual(len(set(pair)), 2)
                    self.assertTrue(all(q.endswith("?") and not numbers(q) for q in pair))
        self.assertEqual(blocks, 12)

    def test_abstain_on_correct_or_multiple_mismatches(self):
        for attempt in ("3 rows of 4 yield 12", "6 rows of 8 yield 48"):
            self.assertIsNone(first_mismatch("3 rows of 4", attempt))
        with self.assertRaises(ValueError):
            first_mismatch("3 rows of 4", "I guessed 14")

    def test_constant_choice_cannot_pass_a_block(self):
        result = analyze(scores(lambda x: [(-1, -2)] * 2))
        self.assertEqual(result["direct"]["correct"], [24, 24])
        self.assertEqual(result["direct"]["first_chosen"], [48, 48])
        self.assertEqual(result["direct"]["all_four"], [0, 0])
        self.assertEqual(result["centered"]["tied"], [48, 48])
        self.assertEqual(result["centered"]["all_eight"], 0)

    def test_context_subtraction_and_pairing(self):
        def biased(row):
            x = {0: -1, 1: -3, None: -2}[row["target"]]
            return [(x, -4), (-6, -6 - x)]
        results = analyze(scores(biased))
        direct, centered = results["direct"], results["centered"]
        self.assertEqual(direct["correct"], [24, 24])
        self.assertEqual(centered["both_wordings_correct"], 48)
        self.assertEqual(centered["all_four"], [12, 12])
        self.assertEqual(centered["all_eight"], 12)
        self.assertEqual(set(centered["both_by_family"].values()), {3})

    def test_wording_and_threshold(self):
        self.assertIsNone(decision(EPS))
        self.assertIsNone(decision(-EPS))
        self.assertEqual(decision(2 * EPS), 0)
        self.assertEqual(decision(-2 * EPS), 1)
        raw = scores(lambda x: [(-1, -2), (-2, -1)])
        self.assertEqual(analyze(raw)["direct"]["changed_wording"], 48)
        self.assertEqual(analyze(raw)["direct"]["both_wordings_correct"], 0)

    def test_reject_incomplete_or_nonfinite_data(self):
        raw = scores(lambda x: [(-1, -2), (-2, -1)])
        for bad in (raw[:-1], raw + raw[:1], [None] + raw[1:]):
            with self.assertRaises(ValueError):
                analyze(bad)
        for v in (None, True, 1, float("nan"), float("-inf")):
            changed = deepcopy(raw)
            changed[0][0][0] = v
            with self.assertRaises(ValueError):
                analyze(changed)
