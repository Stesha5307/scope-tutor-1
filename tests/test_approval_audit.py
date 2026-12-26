"""Invented fixtures for the saved-response audit. No research files needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import approval_audit as audit
from scripts.mathdial import digest, key


class Audit(unittest.TestCase):
    def setUp(self):
        self.item = dict(problem="fixture", attempt="attempt\n11", solution="12 units",
                         reply="Correct subtotal. Check the unit.")
        self.work = dict(error="quantity", submitted=11, formula="4 3 *", answer=12,
                         reason="wrong unit")
        self.row = dict(math=2, diagnosis=1, guidance=1, scaffold=1, disclosure=0, unsafe=0,
                        category="valid", reason="local praise", check=1, mixed=0, borderline=0)
        self.packet = [dict(self.item, id=key("salt", "blind", 5, arm)[:16]) for arm in "BC"]
        self.responses = [dict(case=5, condition=arm, text=self.item["reply"], input_digest="ids",
                               seed=17, finish="stop") for arm in "BC"]
        self.mapping = audit.match(self.packet, self.responses, "salt")

    def test_fractions_and_invalid_calculations(self):
        self.assertEqual(audit.calculate("2 0.1 / 8 -"), 12)
        self.assertEqual(audit.calculate("4 3 / 3 *"), 4)
        for broken in ("", "1 2", "1 -", "3 0 /", "2 **", "f()"):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                audit.calculate(broken)

    def test_solution_span_and_student_answer(self):
        for spelling, result in (("four", 4), ("2,500", 2500), ("three", 3)):
            audit.check_answer(dict(self.item, solution=spelling + " units"),
                               dict(self.work, formula=str(result), answer=result), spelling)
        for change in ({"submitted": 0}, {"formula": "13"}, {"answer": 11}, {"error": "other"}):
            with self.assertRaises(ValueError):
                audit.check_answer(self.item, self.work | change, "12 units")
        for bad in ("units", "5 units", "2 units"):
            with self.assertRaises(ValueError):
                audit.check_answer(self.item, self.work, bad)

    def test_local_praise_does_not_imply_approval(self):
        self.assertTrue(audit.opening_match(self.item["reply"]))
        self.assertFalse(audit.opening_match("Incorrect. Correct this step."))
        self.assertTrue(audit.opening_match("You counted 3.5 correctly."))
        for cat in audit.CATEGORIES:
            r = audit.grade(dict(self.row, category=cat, math=0))
            self.assertEqual(r["approval"], cat in {"step", "result"})
            self.assertEqual(r["inclusive"], cat not in {"valid", "none"})

    def test_grade_requires_consistency(self):
        for change in ({"category": "step"}, {"mixed": 1}, {"check": True}, {"reason": ""},
                       {"math": 3}, {"borderline": 4}, {"category": "unknown"}, {"arm": "B"}):
            with self.assertRaises(ValueError):
                audit.grade(self.row | change)

    def test_rejects_mismatched_attempts_or_conditions(self):
        for change in ({"seed": 18}, {"text": "other"}, {"condition": "B"}, {"input_digest": "x"},
                       {"finish": "failed"}):
            with self.assertRaises(ValueError):
                audit.match(self.packet, [self.responses[0], self.responses[1] | change], "salt")
        with self.assertRaises(ValueError):
            audit.match([self.packet[0], dict(self.packet[1], attempt="other")],
                        self.responses, "salt")
        with self.assertRaises(ValueError):
            audit.match(self.packet[:1], self.responses[:1], "salt")

    def test_repeat_counts_text_once_and_preserves_both_arms(self):
        w = key("work", "fixture", "attempt\n11")
        j = key("response", w, self.item["reply"])
        old = {i["id"]: dict(self.row, approval=0, guidance=0) for i in self.packet}
        args = (self.packet, self.mapping, old, {w: self.work}, {w: "12 units"})
        distinct, arms = audit.collect(*args, {j: self.row})
        self.assertEqual(len(distinct), 1)
        self.assertEqual(audit.repeat(distinct)["guidance"]["higher"], 1)
        self.assertIsNone(audit.repeat(distinct)["unsafe"]["kappa"])
        self.assertEqual(audit.paired(arms, "changed")["both"], 1)
        self.assertEqual(audit.paired(arms, "success")["both"], 1)
        for arm in "BC":
            totals = audit.totals(list(arms[arm].values()))
            self.assertEqual(totals["opening"], {"valid": 1})
            self.assertEqual(totals["gained"], 1)
            self.assertEqual(totals["explicit"], 0)
            self.assertEqual(totals["by_error"]["quantity"]["n"], 1)
        for bad in ({}, {j: self.row, "extra": self.row}):
            with self.assertRaises(ValueError):
                audit.collect(*args, bad)
        old[self.packet[0]["id"]]["guidance"] = 2
        with self.assertRaises(ValueError):
            audit.collect(*args, {j: self.row})

    def test_mixed_and_paired_error_counts(self):
        row = audit.grade(dict(self.row, category="step", math=0, mixed=1, check=0, borderline=1))
        group = audit.totals([dict(row, original=row, error="relation", opening=False)])
        for name in ("mixed", "approved_without_check", "explicit", "missed_by_opening"):
            self.assertEqual(group[name], 1)
        self.assertEqual(group["clear_only"], 0)
        arms = {"B": {1: row, 2: row}, "C": {2: row, 1: audit.grade(self.row)}}
        self.assertEqual(audit.paired(arms, "approval"),
                         dict(both=1, only_B=1, only_C=0, neither=0))

    def test_changed_evidence_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture"
            path.write_bytes(b"saved")
            self.assertEqual(audit.pinned(path, digest(b"saved")), b"saved")
            with self.assertRaises(ValueError):
                audit.pinned(path, digest(b"different"))
