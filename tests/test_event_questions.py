"""Check all invented event keys independently of the model."""

import math
import re
import unittest
from collections import Counter
from unittest.mock import Mock, patch

from scripts.event_questions import challenges, numbers, score_serial, summarize


class EventQuestions(unittest.TestCase):
    def test_serial_order_and_stops(self):
        def single(model, group, pad, *, audit):
            self.assertEqual(len(group), 1)
            self.assertTrue(audit)
            return [group, []]

        with patch("scripts.event_questions.score", side_effect=single) as score:
            check = Mock()
            result = score_serial(None, range(4), 0, audit=True, monitor=check)
            self.assertEqual(result, [[0, 1], [2, 3]])
            self.assertEqual(check.call_count, 4)
            score.reset_mock()
            with self.assertRaises(RuntimeError):
                score_serial(None, range(4), 0, audit=True, monitor=Mock(side_effect=RuntimeError))
            self.assertEqual(score.call_count, 1)

    def test_event_semantics_and_identical_numerals(self):
        rows = list(challenges())
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({(r["question"], r["student_work"]) for r in rows}), 32)
        for topic in ("shelf", "pond", "van", "savings"):
            subset = [r for r in rows if r["topic"] == topic]
            self.assertEqual(len(subset), 8)
            self.assertEqual(len({numbers(r["question"]) for r in subset}), 1)
            self.assertEqual(len({numbers(r["student_work"]) for r in subset}), 1)
            for row in subset:
                gain = re.search(r"went back|landed|\bloaded|earned", row["question"])
                loss = re.search(r"taken off|flew away|unloaded|spent", row["question"])
                self.assertNotEqual(bool(gain), bool(loss))
                a, b, c, answer = numbers(row["student_work"])
                self.assertEqual((a, b, c), numbers(row["question"]))
                self.assertEqual(answer, a + b - c)
                self.assertNotEqual(answer, a + (1 if gain else -1) * (b + c))
                operation = "subtract" if gain else "add"
                expected = re.search(r"(Monday|Friday) means " + operation, row["student_work"])[1]
                for pair in row["hints"]:
                    self.assertIn(expected, pair[row["target"]])
                    self.assertEqual(pair[0].replace("Monday", "Friday"), pair[1])
                work = row["student_work"]
                self.assertEqual(work.index("Monday") > work.index("Friday"), row["reverse"])
            for k in ("question", "student_work"):
                pairs = Counter((r[k], r["target"]) for r in subset)
                for text, _ in pairs:
                    self.assertEqual(pairs[text, 0], pairs[text, 1])

    def test_orders_and_denominators(self):
        ratings = []
        for row in challenges():
            pair = [-1, -2] if row["target"] == 0 else [-2, -1]
            ratings.append([pair, pair])
        good = summarize(ratings)
        self.assertEqual(good["all_four"], 16)
        self.assertEqual(set(good["by_topic"].values()), {16})
        ratings[1][1] = ratings[1][1][::-1]
        one = summarize(ratings)
        self.assertEqual(one["correct"], [16, 16, 16, 15])
        self.assertEqual((one["order_changes"], one["wording_changes"]), (1, 1))
        self.assertEqual((one["both_wordings"], one["all_four"]), (31, 15))
        self.assertEqual(summarize([[[-1, -2]] * 2] * 32)["correct"], [8] * 4)
        tie = summarize([[[-1, -1]] * 2] * 32)
        self.assertEqual((tie["ties"], tie["first_day"], tie["all_four"]), (64, 0, 0))
        with self.assertRaises(ValueError):
            summarize(ratings[:-1])
        ratings[0][1][1] = math.inf
        with self.assertRaises(ValueError):
            summarize(ratings)
