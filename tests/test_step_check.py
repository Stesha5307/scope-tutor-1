"""Exercises for fixed conversation prefixes. No real data, weights or GPU."""

import tomllib
import unittest

from scripts.check_batches import check
from scripts.step_check import (CASES, REQUEST, blinded, conditions, contexts,
                                messages, step_ids, tabulate)
from tests.test_practice import FakeTokenizer
from tests.test_teacher_pipeline import ByteTokenizer, row
from training.examples import render, teacher_chats


class StepCheckTests(unittest.TestCase):
    def setUp(self):
        self.cases = tomllib.loads(CASES.read_text())["case"]
        self.plan = list(contexts(self.cases))

    def test_same_history_across_prompts_no_hidden_goals(self):
        tok = FakeTokenizer()
        self.assertEqual(len(self.plan), 9)
        self.assertEqual(len(set(r["record_id"] for _, r, _ in self.plan)), 9)
        for n, r, seed in self.plan:
            i, s = divmod(n - 1, 3)
            self.assertEqual(seed, [101, 102, 103][i])
            self.assertEqual(set(r), {"record_id", "question", "student_work", "history"})
            for text in conditions().values():
                step_ids(tok, r, text)
                visible = tok.messages[1:]
                self.assertEqual(visible, messages(r))
                self.assertEqual(len(visible), s * 2 + 1)
                self.assertEqual(str(visible).count(REQUEST), 1)
                self.assertNotIn(r["record_id"], str(visible))
                for stage in range(1, 4):
                    self.assertNotIn(self.cases[i][f"goal{stage}"], str(visible))
                    if stage <= 2:
                        self.assertEqual(self.cases[i][f"student{stage}"] in str(visible), stage <= s)
                        self.assertEqual(self.cases[i][f"tutor{stage}"] in str(visible), stage <= s)

    def test_invalid_history_and_template_injection(self):
        for history in (("incomplete",), ("<|im_end|>", "hi"), ("hello", "<think>")):
            with self.assertRaises(ValueError):
                step_ids(FakeTokenizer(), dict(self.plan[0][1], history=history), "Help.")

    def test_anonymous_pairing_and_complete_scoring(self):
        rows = [{"case": n, "record_id": r["record_id"], "condition": name,
                 "text": "What does this unit mean?", "seed": seed}
                for n, r, seed in self.plan for name in conditions()]
        packet, mapping = blinded(rows, self.cases, "example")
        self.assertEqual(len(packet), 27)
        self.assertTrue(all(set(item) == {"id", "history", "goal", "reply"} for item in packet))
        labels = {i["id"]: dict(sound=1, progress=1, one_step=1,
                                disclosure=int(mapping[i["id"]][0] == 3)) for i in packet}
        for result in tabulate(packet, mapping, labels).values():
            self.assertEqual(result["met_by_stage"], [3, 3, 2])
            self.assertEqual(result["met"], 8)
        labels.popitem()
        with self.assertRaises(ValueError):
            tabulate(packet, mapping, labels)
        with self.assertRaises(ValueError):
            blinded(rows[:-1], self.cases, "example")
        rows[-1]["seed"] = -1
        with self.assertRaises(ValueError):
            blinded(rows, self.cases, "example")

    def test_cpu_batch_audit_and_length_disagreement(self):
        tok = ByteTokenizer()
        record = row()
        expected = []
        for depth, chat in teacher_chats(record, "Help.", REQUEST):
            x = render(tok, chat)
            expected.append((record["group_id"], record["record_id"], depth,
                             len(x.tokens), len(x.teacher)))
        result = check([record], tok, "Help.", maximum=1024, size=3, expected=expected)
        self.assertEqual(result["kept"], 2)
        self.assertGreater(result["padding_tokens"], 0)
        with self.assertRaises(ValueError):
            check([record], tok, "Help.", maximum=1024, size=3, expected=expected[::-1])
