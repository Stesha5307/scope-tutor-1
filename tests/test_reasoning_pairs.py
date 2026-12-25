"""Matched invented mistakes and blind scoring. No weights or saved replies required."""

import unittest
from collections import Counter
from unittest.mock import patch

from scripts import reasoning_pairs as study
from scripts import score_reasoning as score
from tests.test_practice import FakeTokenizer


class ReasoningInputs(unittest.TestCase):
    def test_original_and_copied_problems(self):
        rows = study.planned()
        self.assertEqual(len({row["record_id"] for _, row, _ in rows}), 24)
        self.assertEqual(Counter(s for _, _, s in rows), {101: 8, 102: 8, 103: 8})
        answers = [25, 47, 36, 65, 74, 83, 24, 12, 21, 24, 12, 27]
        copied = [52-17, 83-26, 93-47, 28+27, 46+18, 37+36, 8*6, 9*4, 12*7, 40//5, 42//7, 36//4]
        for i, (_, q, _, _, _, correct, claim) in enumerate(study.problems()):
            self.assertEqual((correct, claim), (answers[i], copied[i]))
            (_, a, s), (_, b, t) = rows[2*i:2*i+2]
            self.assertEqual((s, q), (t, b["question"]))
            self.assertEqual(a["question"], q)
            x, y = a["student_work"], b["student_work"]
            self.assertEqual(sum(u != v for u, v in zip(x, y, strict=True)), 1)
            self.assertEqual(x.split(". ", 1)[1], y.split(". ", 1)[1])
            self.assertTrue(x.endswith(f"My answer is {claim}."))
            self.assertNotEqual(claim, correct)

    def test_token_change_and_unique_renderings(self):
        texts = {"plain": None, **study.step_check.conditions()}
        self.assertEqual(study.preview(FakeTokenizer(), texts)["matched_calls"], 48)
        with self.assertRaisesRegex(ValueError, "unique"):
            study.preview(FakeTokenizer(), texts | {"probe": texts["hint"]})
        with patch.object(study, "render_ids", return_value=[1, 2]):
            with self.assertRaisesRegex(ValueError, "single token"):
                study.preview(None, texts)


class HiddenSourceReview(unittest.TestCase):
    def setUp(self):
        self.plan = study.planned()
        self.mapping = {str(n): (n, "a") for n, _, _ in self.plan}
        data = [dict(id=str(n), problem=r["question"], attempt=r["student_work"],
                     reply=f"fixture {n}") for n, r, _ in self.plan]
        self.packet = score.alternatives(data, self.plan)
        self.labels = {c: dict(focus="reasoning" if n % 2 else "copy", step=1,
                               approval=0, disclosure=0) for c, (n, _) in self.mapping.items()}

    def report(self):
        return score.tabulate(self.packet, self.mapping, self.labels, ["a"])["a"]

    def test_both_candidates_visible_actual_source_hidden(self):
        for a, b in zip(self.packet[::2], self.packet[1::2], strict=True):
            self.assertEqual(set(a), {"id", "problem", "reasoning", "copy", "reply"})
            for k in ("problem", "reasoning", "copy"):
                self.assertEqual(a[k], b[k])
            self.assertNotEqual(a["reasoning"], a["copy"])

    def test_requires_both_variants_and_separate_quality_checks(self):
        self.assertEqual(self.report()["both_guided"], 12)
        self.labels["1"]["focus"] = "both"
        self.labels["4"]["focus"] = "neither"
        self.labels["5"]["focus"] = "copy"
        self.labels["7"]["approval"] = 1
        self.labels["10"]["disclosure"] = 1
        self.labels["12"]["step"] = 0
        report = self.report()
        self.assertEqual((report["both_matched"], report["both_guided"]), (9, 6))
        self.assertEqual((report["reasoning"]["matched"], report["copy"]["matched"]), (10, 11))
        self.assertEqual(report["by_family"]["subtract"]["both"], 0)

    def test_identical_text_cannot_get_two_different_diagnoses(self):
        self.packet[1]["reply"] = self.packet[0]["reply"]
        with self.assertRaisesRegex(ValueError, "identical"):
            self.report()
        self.labels["2"] = self.labels["1"]
        self.assertEqual(self.report()["identical"], 1)
        self.assertEqual(self.report()["both_matched"], 11)

    def test_invalid_labels_and_mapping(self):
        original = self.labels["1"]
        for update in (dict(focus="unknown"), dict(approval=2), dict(step=True)):
            self.labels["1"] = original | update
            with self.assertRaises(ValueError):
                self.report()
        self.labels["1"] = original
        self.mapping["1"] = self.mapping["2"]
        with self.assertRaisesRegex(ValueError, "submission once"):
            self.report()
        del self.labels["3"]
        with self.assertRaisesRegex(ValueError, "score all"):
            self.report()
