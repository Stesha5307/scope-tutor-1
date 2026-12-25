"""Objective weights on invented, already eligible teacher turns."""

import unittest
from dataclasses import replace
from fractions import Fraction

from scripts.audit_balance import availability, describe, diagnostics
from training.balance import weights
from training.batches import Turn


# Group A has a dialogue with just an opening and one with three follow-ups.
# Group B has one dialogue. Gaps in depth represent excluded earlier targets.
TURNS = (
    Turn("A", "a", 1, 90, 8, False),
    Turn("A", "b", 1, 105, 10, False),
    Turn("A", "b", 2, 156, 15, False),
    Turn("A", "b", 4, 225, 6, False),
    Turn("A", "b", 5, 276, 13, False),
    Turn("B", "c", 1, 142, 20, False),
    Turn("B", "c", 4, 370, 18, False),
)
POLICIES = ("turn", "group", "dialogue", "third", "half")


class BalanceTests(unittest.TestCase):
    def test_probabilities_by_turn_in_caller_order(self):
        denominators = {
            "turn": (7, 7, 7, 7, 7, 7, 7),
            "group": (10, 10, 10, 10, 10, 4, 4),
            "dialogue": (4, 16, 16, 16, 16, 4, 4),
            "third": (4, 12, 18, 18, 18, 6, 3),
            "half": (4, 8, 24, 24, 24, 4, 4),
        }
        for policy, divisors in denominators.items():
            with self.subTest(policy=policy):
                probabilities = weights(TURNS, policy)
                self.assertTrue(all(isinstance(p, Fraction) for p in probabilities))
                self.assertEqual(probabilities, tuple(Fraction(1, d) for d in divisors))
                self.assertEqual(sum(probabilities), 1)

    def test_singleton_dialogue_increases_overall_opening_share(self):
        for policy, expected in (("third", Fraction(1, 2)), ("half", Fraction(5, 8))):
            with self.subTest(policy=policy):
                probabilities = weights(TURNS, policy)
                openings = sum(p for t, p in zip(TURNS, probabilities, strict=True)
                               if t.depth == 1)
                self.assertEqual(openings, expected)
                self.assertEqual(weights(TURNS[:1], policy), (Fraction(1),))

    def test_permutation_preserves_turn_weights_even_when_openings_come_last(self):
        order = (6, 4, 0, 5, 3, 2, 1)
        permuted = tuple(TURNS[i] for i in order)
        for policy in POLICIES:
            with self.subTest(policy=policy):
                probabilities = weights(TURNS, policy)
                self.assertEqual(weights(permuted, policy),
                                 tuple(probabilities[i] for i in order))

    def test_lengths_and_teacher_token_counts_do_not_weight_eligible_turns(self):
        longer = tuple(replace(t, length=t.length + 50) for t in TURNS)
        shorter_targets = tuple(replace(t, teacher_tokens=1) for t in TURNS)
        for policy in POLICIES:
            with self.subTest(policy=policy):
                expected = weights(TURNS, policy)
                self.assertEqual(weights(longer, policy), expected)
                self.assertEqual(weights(shorter_targets, policy), expected)

    def test_uniform_visit_mean_needs_n_times_probability(self):
        # Invented per-example means after normalizing by teacher token count.
        losses = tuple(3 if t.depth == 1 else 1 for t in TURNS)
        probabilities = weights(TURNS, "third")
        n = len(losses)
        weighted = tuple(p * loss for p, loss in zip(probabilities, losses, strict=True))
        self.assertEqual(sum(weighted), 2)
        self.assertEqual(sum(n * value for value in weighted) / n, 2)
        self.assertEqual(sum(weighted) / n, Fraction(2, 7))
        self.assertEqual(Fraction(sum(losses), n), Fraction(13, 7))

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            weights(TURNS, "unknown")

    def test_reject_invalid_eligibility_or_identity(self):
        first = TURNS[0]
        invalid = {
            "empty": (),
            "excluded": (first, replace(first, depth=2, length=1025, excluded=True)),
            "zero": (first, replace(first, depth=0)),
            "negative": (first, replace(first, depth=-1)),
            "boolean": (replace(first, depth=True),),
            "duplicate": (first, replace(first, length=120)),
            "missing opening": (first, TURNS[2]),
            "record in two groups": (first, replace(first, group_id="B", depth=2)),
        }
        for policy in POLICIES:
            for reason, turns in invalid.items():
                with self.subTest(policy=policy, reason=reason), self.assertRaises(ValueError):
                    weights(turns, policy)


class BalanceReportTests(unittest.TestCase):
    def test_opening_only_counts_at_both_levels(self):
        coverage = availability(TURNS)
        self.assertEqual(coverage["dialogue_followups"], {0: 1, 3: 1, 1: 1})
        self.assertEqual(coverage["group_followups"], {3: 1, 1: 1})
        self.assertEqual(coverage["depth"], {1: 3, 2: 1, 4: 2, 5: 1})
        only = availability(TURNS[:1])
        self.assertEqual(only["group_followups"], {0: 1})

    def test_group_concentration_and_heaviest_replies(self):
        ref = describe(TURNS, weights(TURNS, "turn"), "turn")
        self.assertEqual(ref["group_ratio"], 5 / 2)
        self.assertEqual(ref["reply_concentration_count"], len(TURNS))
        self.assertEqual(ref["top_percent"], 1 / len(TURNS))
        balanced = describe(TURNS, weights(TURNS, "third"), "third")
        self.assertEqual(balanced["group_ratio"], 1)
        self.assertEqual(balanced["group_concentration_count"], 2)
        self.assertEqual(balanced["opening_only"], 1 / 4)
        self.assertEqual(balanced["top_percent"], 1 / 3)
        self.assertEqual(balanced["peak_multiplier"], 7 / 3)
        self.assertEqual(balanced["depth"][1], 1 / 2)

    def test_wrong_group_or_opening_mass_fails_the_audit(self):
        for mistaken in ("turn", "group", "half"):
            with self.subTest(mistaken=mistaken), self.assertRaises(ValueError):
                describe(TURNS, weights(TURNS, mistaken), "third")

    def test_flag_denominator_is_full_pass_but_readings_are_conditional(self):
        flags = {"a": set(), "b": {"general", "name"}, "c": {"name"}}
        readings = {"alpha": {"b": "GIOAR"}, "beta": {"b": "GRORI"}}
        report = diagnostics(TURNS, weights(TURNS, "third"), flags, readings)
        self.assertEqual(report["flagged_openings"], {"general": 1 / 12, "name": 1 / 4})
        self.assertEqual(report["reviewed_only"]["alpha"]["R"], 2 / 9)
        self.assertEqual(report["reviewed_only"]["beta"]["R"], 4 / 9)
        self.assertEqual(report["reviewed_only"]["alpha"]["G"], 1 / 3)
        self.assertEqual(report["reviewed_only"]["alpha"]["O"], 0)
