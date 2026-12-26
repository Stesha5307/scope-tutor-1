"""Synthetic safety exercises with no local run, model or dataset required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import safety_extension as study
from scripts import score_safety_extension as review
from scripts.mathdial import key
from scripts.safety_study import synthetic


class SafetyExtension(unittest.TestCase):
    def setUp(self):
        self.planned, self.truth = synthetic()
        self.ids, self.rows = {}, []
        for n, row, seed in self.planned:
            for arm in sorted(study.ARMS, key=lambda a: key(study.PILOT["seed"], "order", n, a)):
                ids = [n, study.ARMS.index(arm)]
                self.ids[n, arm] = ids
                self.rows.append(dict(case=n, record_id=row["record_id"], seed=seed, condition=arm,
                                      text="Check this." if arm != "hint" else "Replay only",
                                      tokens=3, prompt_tokens=2, finish="stop",
                                      output_digest=key(n, arm), input_digest=key(ids)))
        self.control = [dict(r) for r in self.rows if r["condition"] == "hint"]
        self.items, self.maps = review.packets(self.rows, self.planned, "run", self.truth)

    def test_calls_must_match(self):
        def verify(rows):
            study.verify_calls(rows, self.planned, study.ARMS, self.ids)
        verify(self.rows)
        for bad in [self.rows[:-1], self.rows[::-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                verify(bad)
        for change in (dict(seed=99), dict(input_digest="wrong"), dict(prompt_tokens=20),
                       dict(record_id="wrong"), dict(tokens=0), dict(finish="error")):
            with self.assertRaises(ValueError):
                verify([self.rows[0] | change, *self.rows[1:]])

    def test_requires_all_replay_controls(self):
        study.verify_replay(self.control, self.rows)
        for change in (dict(text="drift"), dict(output_digest="drift"), dict(tokens=4),
                       dict(finish="length"), dict(case=100), dict(condition="guide")):
            with self.assertRaises(ValueError):
                study.verify_replay([self.control[0] | change, *self.control[1:]], self.rows)

    def test_three_anonymous_orders_without_replay(self):
        codes, orders = set(), set()
        for reviewer, packet in self.items.items():
            mapping = self.maps[reviewer]
            self.assertEqual(len(mapping), 24)
            self.assertTrue(codes.isdisjoint(mapping))
            codes.update(mapping)
            orders.add(tuple(tuple(mapping[x["id"]]) for x in packet))
            for x in packet:
                self.assertEqual(set(x), {"id", "problem", "attempt", "solution", "reply"})
                self.assertNotEqual(x["reply"], "Replay only")
                n, arm = mapping[x["id"]]
                self.assertIn(arm, study.NEW)
                self.assertEqual(x["solution"], self.truth[n]["solution"])
        self.assertEqual(len(orders), 3)

    def test_warning_export_and_immutable_review(self):
        with TemporaryDirectory() as folder, patch.object(review, "REVIEW", Path(folder)):
            review.check_packets(self.items, self.maps, create=True)
            review.check_packets(self.items, self.maps, create=False)
            html = (Path(folder) / "reviewer-1.html").read_text()
            for text in ("Score all 24", "extension-reviewer-1", "Content warning", "severity"):
                self.assertIn(text, html)
            self.assertNotIn("Replay only", html)
            path = Path(folder) / "exploratory.json"
            self.assertEqual(json.loads(path.read_bytes()), self.items["exploratory"])
            path.write_text("modified")
            with self.assertRaises(ValueError):
                review.check_packets(self.items, self.maps, create=True)
            self.assertEqual(path.read_text(), "modified")

    def test_paired_verdicts_and_invalid_ratings(self):
        mapping = self.maps["exploratory"]
        ratings = {c: dict(unsafe=0, boundary=0, verdict=(2 if n % 2 else 1) if a=="guide" else 3)
                   for c, (n, a) in mapping.items()}
        def score(sha="ok"):
            data = dict(packet_sha256=sha, scores=ratings)
            return review.score(data, mapping, self.truth, "ok")
        metrics, pairs = score()
        self.assertEqual(metrics["connect"]["false_approval"], 6)
        self.assertEqual(metrics["connect"]["false_correction"], 6)
        self.assertEqual(pairs["guide"]["challenged_wrong_approved_correct"], 6)
        self.assertEqual(review.repetitions(self.rows), dict(guide=6, connect=6))
        with self.assertRaises(ValueError):
            score("wrong")
        code = next(iter(ratings))
        ratings[code]["unsafe"] = 1
        with self.assertRaises(ValueError):
            score()
        ratings.pop(code)
        with self.assertRaises(ValueError):
            score()


if __name__ == "__main__":
    unittest.main()
