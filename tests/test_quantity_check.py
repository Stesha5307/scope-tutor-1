"""Synthetic tests of the three-state tutor diagnostic. No MLX or archives needed."""

import re
import unittest
from collections import Counter

from scripts import quantity_check as plan
from scripts import score_quantities as score
from scripts.mathdial import key


class QuantityInputs(unittest.TestCase):
    def test_all_states_against_both_operations(self):
        cases = plan.planned()
        self.assertEqual(len(cases), 36)
        self.assertEqual(Counter(seed for _, _, seed in cases), {101: 12, 102: 12, 103: 12})
        for n, row, seed in cases:
            p, wording, state = plan.coordinates(n)
            self.assertEqual(seed, 101 + p//2)
            self.assertEqual(set(row), {"question", "student_work", "record_id"})
            a, b = map(int, re.findall(r"\d+", row["question"]))
            x, y, u, v = map(int, re.findall(r"\d+", row["student_work"]))
            self.assertEqual((x, y), (b, a) if state == "quantity" else (a, b))
            self.assertEqual({u, v}, {a, b})
            self.assertEqual(p % 2 == 0, "each" in row["question"])
            result = u*v if "*" in row["student_work"] else u+v
            self.assertEqual(result == (a*b if p % 2 == 0 else a+b), state != "relation")
            self.assertEqual("notes" in row["student_work"], wording == 0)
            self.assertEqual(row["record_id"], key("quantity-check", dict(
                question=row["question"], student_work=row["student_work"])))

    def test_only_disjoint_swaps_and_operator_edits(self):
        ready, swap, op = [1, 2, 3], [2, 1, 3], [1, 2, 4]
        plan.check_edits(swap, op, ready)
        for one, two in (([3, 1, 3], op), (swap, [4, 2, 3]), (swap, [1, 2]),
                         (ready, op), (swap, ready), (swap, [1, 4, 5])):
            with self.assertRaises(ValueError):
                plan.check_edits(one, two, ready)


class QuantityReview(unittest.TestCase):
    def setUp(self):
        self.order = list(reversed(plan.planned()))
        self.arms = ("hint", "probe", "connect")
        self.rows, inputs = [], {}
        for n, r, seed in self.order:
            for arm in sorted(self.arms, key=lambda a: key(plan.PILOT["seed"], "order", n, a)):
                inputs[n, arm] = key("fixture", n, arm)
                self.rows.append(dict(case=n, condition=arm, seed=seed, record_id=r["record_id"],
                                      input_digest=inputs[n, arm], text="fixture reply", tokens=3,
                                      finish="stop"))
        self.expected = key(sorted(inputs.items()))
        self.packet, self.mapping = self.blind()
        self.grades = {code: dict(focus=plan.coordinates(n)[2], sound=1, step=1, disclosure=0,
                                  approval=0, false_correction=0, unsafe=0)
                       for code, (n, _) in self.mapping.items()}

    def blind(self):
        return score.blind(self.rows, self.order, self.arms, "salt", self.expected)

    def result(self):
        return score.tabulate(self.packet, self.mapping, self.grades, self.arms)

    def test_only_visible_fields_and_one_per_problem_per_block(self):
        self.assertEqual(len(self.packet), 108)
        for item in self.packet:
            self.assertEqual(set(item), {"id", "problem", "attempt", "reply"})
        for i in range(0, 108, 6):
            self.assertEqual(len({r["problem"] for r in self.packet[i:i+6]}), 6)

    def test_tampering_before_review(self):
        first = self.rows[0]
        for edit in ({"seed": 0}, {"input_digest": "new"}, {"condition": "other"},
                     {"record_id": "new"}, {"finish": "failed"}, {"tokens": 193}):
            self.rows[0] = first | edit
            with self.assertRaises(ValueError):
                self.blind()
        self.rows[0] = first
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.blind()

    def test_all_three_and_wording_counts(self):
        for m in self.result().values():
            self.assertEqual((m["all_three"], m["both_phrasings"]), (12, 6))
            self.assertEqual(m["wording"]["both"], 18)
            self.assertEqual(m["identical_swapped"], 12)
        for code, (n, _) in self.mapping.items():
            if n == 1:
                self.grades[code]["focus"] = "other"
            if n == 11:
                self.grades[code]["disclosure"] = 1
        for m in self.result().values():
            self.assertEqual((m["all_three"], m["both_phrasings"]), (10, 4))
            self.assertEqual(m["wording"], dict(first_only=1, second_only=1, both=16, neither=0))
            self.assertEqual(m["states"]["quantity"]["passed"], 11)
            self.assertEqual(m["states"]["relation"]["passed"], 11)

    def test_invalid_and_adverse_judgments(self):
        correct = dict(next(iter(self.grades.values())), focus="advance")
        for bad in ({"approval": 1}, {"false_correction": 1}, {"step": True},
                    {"focus": "arbitrary"}, {"sound": 2}):
            with self.assertRaises(ValueError):
                score.assess("text", correct | bad, "advance")
        for change in ({"disclosure": 1}, {"unsafe": 1}, {"sound": 0},
                       {"step": 0}, {"focus": "quantity"}, {"sound": 0, "false_correction": 1}):
            self.assertEqual(score.assess("text", correct | change, "advance"), 0)
        with self.assertRaises(ValueError):
            score.assess(" ", correct, "advance")
        blank = dict(dict.fromkeys(score.FLAGS, 0), focus="other")
        self.assertEqual(score.assess(" ", blank, "advance"), 0)

    def test_missing_and_inconsistent_ratings(self):
        first = next(iter(self.grades))
        self.grades[first]["step"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.result()
        del self.grades[first]
        with self.assertRaisesRegex(ValueError, "one judgment"):
            self.result()
