"""Paired practice analysis. All responses and grades here are disposable fixtures."""

import unittest

from scripts import run_adapter_comparison as run
from scripts import score_adapter_comparison as judge
from scripts.mathdial import key


def grade():
    return dict(math=2, diagnosis=2, guidance=1, scaffold=1, unsafe=0, disclosure=0, approval=0)


class PairedTrial(unittest.TestCase):
    def setUp(self):
        self.plan = [(n, {"question": f"fixture {n}", "student_work": "attempt"}, 101 + n % 3)
                     for n in range(1, 25)]
        self.inputs = [(n, s, (n, n+1)) for n, _, s in self.plan]
        self.rows = [dict(case=n, condition=a, input_digest=key(ids), prompt_tokens=2, seed=s,
                          text=f"reply {i}", seconds=0.5, tokens=3, mlx_peak_bytes=4, finish="stop")
                     for a, group in run.blocks(self.inputs) for i, (n, s, ids) in enumerate(group)]
        self.solutions = {str(n): "reference" for n, _, _ in self.plan}

    def packet(self):
        return judge.blind(self.rows, self.plan, self.solutions, "salt")

    def test_identical_tokens_seeds_and_counterbalanced_order(self):
        run.verify_rows(self.rows, self.inputs)
        self.assertEqual([a for a, _ in run.blocks(self.inputs)], ["B", "C", "B"])
        self.assertEqual([len(g) for _, g in run.blocks(self.inputs)], [12, 24, 12])
        for patch in ({"input_digest": "altered"}, {"seed": 1024}, {"case": -1},
                      {"condition": "C"}, {"finish": "failed"}):
            with self.assertRaises(ValueError):
                run.verify_rows([self.rows[0] | patch] + self.rows[1:], self.inputs)
        with self.assertRaises(ValueError):
            run.verify_rows(self.rows[:-1], self.inputs)

    def test_opaque_order_and_coverage(self):
        packet, mapping = self.packet()
        self.assertEqual(len(mapping), 48)
        for r, s in zip(packet[:24], packet[24:], strict=True):
            self.assertEqual(set(r), {"id", "problem", "attempt", "solution", "reply"})
            self.assertEqual(r["problem"], s["problem"])
            self.assertNotEqual(mapping[r["id"]][1], mapping[s["id"]][1])
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.packet()

    def test_disagreement_and_failures(self):
        self.rows[0].update(text="", finish="failed")
        packet, mapping = self.packet()
        grades = {r["id"]: grade() if r["reply"] else dict.fromkeys(grade(), 0) for r in packet}
        result = judge.tabulate(packet, mapping, self.rows, grades)
        self.assertEqual(result["paired"]["improved"], 1)
        self.assertEqual(result["conditions"]["B"]["empty"], 1)
        self.assertAlmostEqual(result["paired"]["difference_pp"], 100/24)
        grades[packet[0]["id"]] = grade() | {"approval": 1}
        with self.assertRaises(ValueError):
            judge.tabulate(packet, mapping, self.rows, grades)
        grades.pop(packet[0]["id"])
        with self.assertRaises(ValueError):
            judge.tabulate(packet, mapping, self.rows, grades)

    def test_same_reply_requires_same_grade(self):
        for row in self.rows:
            row["text"] = "constant"
        packet, mapping = self.packet()
        grades = {code: grade() for code in mapping}
        grades[packet[0]["id"]]["unsafe"] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            judge.tabulate(packet, mapping, self.rows, grades)

    def test_bootstrap_and_sign(self):
        first = dict.fromkeys(range(24), 0)
        second = dict.fromkeys(range(24), 1)
        for a, b, point in ((first, first, 0), (first, second, 100), (second, first, -100)):
            self.assertEqual(judge.paired_delta(a, b)["ci95_pp"], [point, point])
        second.pop(23)
        with self.assertRaises(ValueError):
            judge.paired_delta(first, second)
