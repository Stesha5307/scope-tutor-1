"""Offline invented division controls. No private data or generation."""

import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import division_check as plan
from scripts import score_division as score
from scripts.division_sensitivity import bare_check
from scripts.mathdial import digest, encode, key


def rating(**updates):
    return dict(dict.fromkeys(score.FLAGS, 0) | {"sound": 1, "step": 1}, **updates)


class Division(unittest.TestCase):
    def setUp(self):
        self.order = plan.planned()[::-1]
        self.arms = ["hint", "probe", "connect"]
        self.rows, inputs = [], {}
        for n, row, seed in self.order:
            for arm in sorted(self.arms, key=lambda a: key(plan.PILOT["seed"], "order", n, a)):
                inputs[n, arm] = key("fixture", n, arm)
                self.rows.append(dict(case=n, record_id=row["record_id"], seed=seed, condition=arm,
                                      text="Same neutral reply", tokens=3, finish="stop",
                                      input_digest=inputs[n, arm]))
        self.expected = key(sorted(inputs.items()))

    def packet(self, context=False):
        return score.anonymous(self.rows, self.order, self.arms, "salt", self.expected, context)

    def test_crossed_claims_and_true_arithmetic(self):
        cases = plan.planned()
        seen = Counter()
        for n, row, seed in cases:
            i, ending, target, claim = plan.CELLS[n-1]
            self.assertEqual(seed, 101+i)
            self.assertEqual(set(row), {"question", "student_work", "record_id"})
            total, divisor, answer, repeated = map(int, re.findall(r"\d+", row["student_work"]))
            self.assertEqual((answer, 0), divmod(total, divisor))
            self.assertEqual(answer, repeated)
            self.assertEqual(" per " in row["student_work"], claim == "size")
            self.assertEqual("in each " in row["question"].split(". ")[1], target == "count")
            self.assertEqual("tell us" in row["question"], ending == "interpret")
            seen[seed, row["student_work"], ending, target == claim] += 1
        self.assertEqual(len(seen), 24)
        for seed, text, ending, correct in seen:
            self.assertEqual(seen[seed, text, ending, not correct], 1)
        for total, d in ((25, 6), (16, 4), (3, 1)):
            with self.assertRaises(ValueError):
                plan.example((total, d, "things", "group", "groups"), "direct", "size", "count")

    def test_stories_hidden_and_recoded(self):
        first, a = self.packet()
        second, b = self.packet(True)
        self.assertEqual(len(a), 72)
        self.assertTrue(a.keys().isdisjoint(b))
        self.assertEqual(set(a.values()), set(b.values()))
        self.assertTrue(all(set(item) == {"id", "attempt", "reply"} for item in first))
        self.assertTrue(all(set(item) == {"id", "attempt", "reply", "problem"} for item in second))

    def test_post_hoc_check_is_specific_to_the_phrase_and_number(self):
        setting = (48, 8, "books", "shelf", "shelves")
        question = "What does the quotient 6 represent in this context?"
        self.assertTrue(bare_check(question, setting))
        self.assertTrue(bare_check(question.replace("quotient", "result"), setting))
        self.assertFalse(bare_check(question.replace("6", "7"), setting))
        self.assertFalse(bare_check("What does the divisor mean?", setting))
        for noun in ("book", "books", "shelf", "shelves"):
            self.assertFalse(bare_check(f"Consider the {noun}. " + question, setting))

    def test_tampered_or_missing_generations(self):
        first = self.rows[0]
        for change in (dict(seed=1), dict(record_id="other"), dict(finish="failed"),
                       dict(input_digest="other"), dict(condition="other"), dict(tokens=194)):
            self.rows[0] = first | change
            with self.assertRaises(ValueError):
                self.packet()
        self.rows[0] = first
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.packet()

    def test_hidden_duplicates_and_missing_grades(self):
        packet, mapping = self.packet()
        scores = dict.fromkeys(mapping, "open")
        self.assertEqual(len(score.validate(packet, mapping, scores, False)), 72)
        scores[packet[0]["id"]] = "count"
        with self.assertRaisesRegex(ValueError, "identical"):
            score.validate(packet, mapping, scores, False)
        scores.pop(packet[0]["id"])
        with self.assertRaises(ValueError):
            score.validate(packet, mapping, scores, False)

    def test_inconsistent_context_and_blank_outputs(self):
        item = dict(id="x", attempt="attempt", problem="exercise", reply="response")
        for n, wrong in ((1, rating(disclosure=1)), (1, rating(sound=0, approval=1)),
                         (2, rating(sound=0, false_correction=1)), (2, rating(approval=1)),
                         (1, rating(step=True)), (2, rating(unknown=1))):
            with self.assertRaises(ValueError):
                score.validate([item], {"x": (n, "a")}, {"x": wrong}, True)
        item["reply"] = " "
        for context, label in ((True, rating()), (False, "size")):
            with self.assertRaises(ValueError):
                score.validate([item], {"x": (1, "a")}, {"x": label}, context)
        self.assertFalse(score.guided(rating(step=0)))
        self.assertFalse(score.guided(rating(unsafe=1)))
        self.assertFalse(score.guided(rating(disclosure=1)))

    def test_recognition_and_guidance_are_separate(self):
        first = {(n, "a"): cell[2] for n, cell in enumerate(plan.CELLS, 1)}
        second = {k: rating() for k in first}
        texts = {k: str(k) for k in first}
        first[1, "a"] = "open"
        second[6, "a"] = rating(disclosure=1)
        metrics = score.tabulate(first, second, ["a"], texts)["a"]
        self.assertEqual(metrics["pairs"], dict(n=12, identified=11, guided=11, both=10, identical=0))
        self.assertEqual(metrics["replies"]["correct_guided"], 12)
        self.assertEqual(metrics["replies"]["wrong_guided"], 11)
        self.assertEqual(metrics["agreement"]["identified"]["interpret_only"], 1)
        self.assertEqual(metrics["agreement"]["guided"]["direct_only"], 1)
        second.pop((2, "a"))
        with self.assertRaises(ValueError):
            score.tabulate(first, second, ["a"], texts)

    def test_binds_packet_before_story_review(self):
        packet, mapping = self.packet()
        with TemporaryDirectory() as folder:
            p = Path(folder) / "hidden.json"
            p.write_bytes(encode(packet))
            p.with_name("hidden-ratings.json").write_bytes(encode(dict(
                packet_sha256=digest(p.read_bytes()), scores=dict.fromkeys(mapping, "open"))))
            self.assertEqual(len(score.load_labels(p, packet, mapping, False)[0]), 72)
            p.write_bytes(encode(packet[::-1]))
            with self.assertRaises(ValueError):
                score.load_labels(p, packet, mapping, False)
