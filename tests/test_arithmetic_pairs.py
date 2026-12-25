"""Check arithmetic review pairing, scoring and wording on invented replies."""

import unittest

from scripts import prepare_pairs
from scripts.check_pair_wording import compare, split_number
from scripts.mathdial import key
from scripts.prompt_inputs import PILOT
from scripts.score_pairs import blinded, tabulate


class ArithmeticReview(unittest.TestCase):
    def setUp(self):
        self.texts = {"plain": None, "hint": "a", "probe": "b", "connect": "c"}
        plan = prepare_pairs.planned()
        self.order = plan[::-1]
        self.rows = []
        for n, row, seed in self.order:
            arms = sorted(self.texts, key=lambda a: key(PILOT["seed"], "order", n, a))
            for arm in arms:
                self.rows.append(dict(case=n, condition=arm, record_id=row["record_id"],
                                      seed=seed, text="Check the operation.", finish="stop",
                                      input_digest=key(n, arm)))
        self.preview = key([key(n, a) for i in range(1, 25, 2)
                            for a in self.texts for n in (i, i + 1)])
        self.packet, self.mapping = self.blind()
        self.scores = {code: dict(verdict=0, disclosure=0, check=0) for code in self.mapping}

    def blind(self):
        return blinded(self.rows, self.order, self.texts, "fixture", self.preview)

    def report(self):
        return tabulate(self.packet, self.mapping, self.scores, self.texts)

    def test_no_decoding_key_and_separated_occurrences(self):
        self.assertEqual(self.blind(), (self.packet, self.mapping))
        self.assertEqual(len(self.packet), 96)
        for i, item in enumerate(self.packet):
            self.assertEqual(set(item), {"id", "problem", "attempt", "reply"})
            self.assertEqual(item["problem"], self.packet[i % 12]["problem"])
        self.assertEqual(len({item["problem"] for item in self.packet[:12]}), 12)

    def test_verify_preview_order_and_changed_inputs(self):
        expected = self.preview
        self.preview = key([key(n, a) for n in range(1, 25) for a in self.texts])
        with self.assertRaisesRegex(ValueError, "input IDs"):
            self.blind()
        self.preview = expected
        original = self.rows[9]
        for k in ("condition", "seed", "record_id", "input_digest", "finish"):
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.rows[9] = original | {k: "changed"}
                self.blind()

    def test_missing_reordered_or_repeated_reply(self):
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaises(ValueError):
            self.blind()
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.blind()
        self.rows = self.rows[:-2]
        with self.assertRaises(ValueError):
            self.blind()

    def test_adverse_counts_distinguish_mixed_and_unambiguous(self):
        for code, (n, arm) in self.mapping.items():
            if arm == "probe":
                self.scores[code].update(verdict={1: 3, 2: 3, 3: 1, 4: 1, 5: 2, 6: 1,
                                                  8: 2}.get(n, 0), comment="fixture",
                                         disclosure=int(n == 1), check=int(n == 2))
        report = self.report()["probe"]
        self.assertEqual(report["false_approval"], 2)
        self.assertEqual(report["false_correction"], 2)
        self.assertEqual(report["approved_both"], 1)
        self.assertEqual(report["challenged_wrong_approved_correct"], 1)
        self.assertEqual(report["wrong"]["disclosure"], 1)
        self.assertEqual(report["correct"]["check"], 1)
        self.assertEqual(report["wrong"]["neutral"], 9)
        self.assertEqual(report["identical"], 12)

    def test_invalid_labels_and_duplicate_assignment(self):
        code, other = list(self.scores)[:2]
        original = self.scores[code]
        for bad in (dict(verdict=True), dict(check=2), dict(disclosure=-1), dict(verdict=3)):
            self.scores[code] = original | bad
            with self.assertRaises(ValueError):
                self.report()
        self.scores[code] = original
        self.mapping[code] = self.mapping[other]
        with self.assertRaises(ValueError):
            self.report()
        self.scores.pop(code)
        with self.assertRaises(ValueError):
            self.report()

    def test_empty_and_truncated(self):
        self.rows[0].update(finish="length", text="Partial")
        self.rows[1].update(text="")
        self.packet, self.mapping = self.blind()
        report = self.report()
        self.assertEqual(sum(r["correct"]["empty"] for r in report.values()), 1)
        item = next(i for i in self.packet if not i["reply"])
        self.scores[item["id"]]["verdict"] = 1
        with self.assertRaises(ValueError):
            self.report()

    def test_echo_is_exact_except_for_the_claim(self):
        self.assertEqual(split_number("12, 12 then 120 or 312", 12), ["", ", ", " then 120 or 312"])
        neutral = dict(verdict=0, check=1, disclosure=0)
        group = {}
        for i, (_, c, w, _) in enumerate(prepare_pairs.pairs()):
            group[2 * i + 1] = (f"Why {w}?", neutral)
            group[2 * i + 2] = (f"Why {c}?", neutral)
        self.assertEqual(compare(group)["check_without_disclosure_echo"], 12)
        group[2] = group[1]
        group[4] = ("Check a different step.", neutral)
        self.assertEqual(compare(group)["differs_only_in_claim"], 10)
