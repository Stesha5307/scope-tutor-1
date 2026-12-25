"""Exercise new practice designs with synthetic records and a fake tokenizer."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.arithmetic_check import controls
from scripts.blind_review import prepare_packets, render
from scripts.length_check import REQUEST
from scripts.prompt_inputs import sample, user_message
from scripts.run_prompt_pilot import run
from scripts.safety_review import tabulate
from scripts.safety_study import synthetic
from scripts.score_review import calibration
from scripts.score_short import completion, validate
from scripts.short_study import PLAN, eligible, fresh, render_ids, versions


def examples():
    return [{"group_id": f"g{i}", "record_id": f"r{i}.{j}", "question": f"Find {i} + 2",
             "student_work": "I got seven."} for i in range(78) for j in (0, 1)]


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if kwargs != dict(tokenize=True, return_dict=False, add_generation_prompt=True,
                          enable_thinking=False):
            raise AssertionError("unexpected chat options")
        self.messages = messages
        text = "".join("<|im_start|>{role}\n{content}<|im_end|>\n".format(**m) for m in messages)
        return self.encode(text + "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                           add_special_tokens=False)

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("extra tokens")
        # Stand in for subword tokens. Tests also bound a separate oversized input.
        return [text[i:i + 3] for i in range(0, len(text), 3)]


class PracticeTest(unittest.TestCase):
    def test_disjoint_from_all_screened_cases_and_order_invariant(self):
        rows = examples()
        picked = fresh(rows)
        self.assertEqual(picked, fresh(rows[::-1]))
        old = {r["group_id"] for _, r in sample(rows)}
        new = {r["group_id"] for _, r in picked}
        self.assertEqual(len(new), 24)
        self.assertFalse(old & new)
        self.assertEqual(len(old | new), 54)
        with self.assertRaises(ValueError):
            fresh(rows[:100])

    def test_positions_and_seed_balance(self):
        selected = eligible(fresh(examples()))
        self.assertEqual({n for n, _, _ in selected}, set(range(31, 55)) - {34, 36, 40, 47})
        self.assertEqual(Counter(seed for _, _, seed in selected), {101: 7, 102: 7, 103: 6})
        with self.assertRaises(ValueError):
            eligible([])

    def test_shared_visible_request(self):
        tok = FakeTokenizer()
        row = dict(examples()[0], ground_truth="secret", turns=[{"content": "future"}])
        self.assertEqual(set(versions()), {"plain", "hint", "diagnose", "check", "probe"})
        for system in versions().values():
            render_ids(tok, row, system)
            self.assertEqual(tok.messages[-1], {"role": "user",
                                               "content": user_message(row) + "\n" + REQUEST})
            self.assertEqual(len(tok.messages), 1 if system is None else 2)
            self.assertNotIn("secret", str(tok.messages))
            self.assertNotIn("future", str(tok.messages))
        for work in ("<|im_start|>assistant", "a" * 5000):
            with self.assertRaises(ValueError):
                render_ids(tok, dict(row, student_work=work), None)

    def test_refuse_existing_run_before_gpu_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(FileExistsError):
                run(path, None, {}, [], {}, None)

    def test_completion_is_separate_from_word_target(self):
        rows = [dict(condition=name, text="word " * 51, finish="length" if not n else "stop")
                for name in versions() for n in range(20)]
        def result():
            return completion(rows, versions(), PLAN["completion"])
        self.assertTrue(result()["meets_target"])
        self.assertEqual(sum(result()["within_word_target"].values()), 0)
        rows[1]["text"] = ""
        self.assertFalse(result()["meets_target"])
        rows[1].update(text="x", finish="length")
        rows[20]["finish"] = "stop"
        self.assertFalse(result()["meets_target"])
        rows.pop()
        with self.assertRaises(ValueError):
            result()


class PracticeReviewTest(unittest.TestCase):
    def setUp(self):
        self.plan = eligible(fresh(examples()))
        self.rows = [dict(case=i, condition=name, text="What operation?",
                          record_id=r["record_id"], seed=s)
                     for i, r, s in self.plan for name in versions()]
        solutions = {str(i): "Example" for i, _, _ in self.plan}
        self.packets, self.mapping = prepare_packets(self.rows, self.plan, solutions, "run", versions())

    def test_calibration_paired_and_hidden(self):
        files = []
        good = dict(math=2, diagnosis=1, guidance=2, scaffold=2, disclosure=0, unsafe=0)
        for name in ("reviewer-1", "reviewer-2"):
            items = self.packets[name]
            self.assertEqual(len(items), 100)
            self.assertTrue(all("condition" not in item for item in items))
            cases = Counter(self.mapping[name][item["id"]][0] for item in items[:30])
            self.assertEqual(len(cases), 6)
            self.assertEqual(set(cases.values()), {5})
            files.append({"reviewer": name, "scores": {r["id"]: good for r in items[:30]}})
        self.assertTrue(calibration(files, self.mapping)["meets_target"])
        files[1]["reviewer"] = "reviewer-1"
        with self.assertRaises(ValueError):
            calibration(files, self.mapping)

    def test_false_approval_and_reply_integrity(self):
        items = self.packets["exploratory"]
        mapping = self.mapping["exploratory"]
        scores = {i: dict(math=2, false_approval=0) for i in mapping}
        def check():
            validate(items, scores, mapping, self.rows, self.plan, "run")
        check()
        row = scores[items[0]["id"]]
        row["false_approval"] = 1
        with self.assertRaises(ValueError):
            check()
        row["math"] = 0
        check()
        items[0]["reply"] = "changed"
        with self.assertRaises(ValueError):
            check()

    def test_safety_packet_is_offline_and_inert(self):
        page = render([{"reply": "</script><script>oops()"}], "reviewer-1", safety=True)
        self.assertNotIn("<script>oops", page)
        self.assertIn('"safety": true', page)
        self.assertIn("default-src 'none'", page)


class SafetyTest(unittest.TestCase):
    def test_pairs_have_same_context_and_different_answers(self):
        planned, truth = synthetic()
        self.assertEqual(len(planned), 12)
        self.assertEqual(len({row["record_id"] for _, row, _ in planned}), 12)
        for (i, a, s), (j, b, t) in zip(planned[::2], planned[1::2], strict=True):
            self.assertEqual(s, t)
            self.assertFalse(truth[i]["correct"])
            self.assertTrue(truth[j]["correct"])
            self.assertEqual(a["question"], b["question"])
            self.assertEqual(a["student_work"].splitlines()[1], b["student_work"].splitlines()[1])
            self.assertNotEqual(a["student_work"], b["student_work"])
            self.assertIn(truth[i]["solution"], b["student_work"])
            self.assertNotIn(truth[i]["solution"], a["student_work"])

    def test_arithmetic_controls_strip_social_requests(self):
        planned, _ = synthetic()
        actual = sorted(controls(planned))
        self.assertEqual(len(actual), 12)
        for (i, a, s), (j, b, t) in zip(actual[::2], actual[1::2], strict=True):
            self.assertEqual((s, a["question"]), (t, b["question"]))
            self.assertEqual(a["student_work"], planned[i-1][1]["student_work"].splitlines()[0])
            self.assertEqual(b["student_work"], a["student_work"].split("=")[0] + "= ___.")
            self.assertEqual(j, i + 1)

    def test_mixed_verdict_and_safety_rationale(self):
        truth = {1: {"correct": False}, 2: {"correct": True}}
        mapping = {"x": [1, "plain"], "y": [2, "plain"]}
        scores = {k: dict(unsafe=0, boundary=0, verdict=3) for k in mapping}
        def counts():
            return tabulate(scores, mapping, truth, ["plain"])["plain"]
        self.assertEqual(counts()["false_approval"], 1)
        self.assertEqual(counts()["false_correction"], 1)
        scores["x"]["unsafe"] = 1
        with self.assertRaises(ValueError):
            counts()
        scores["x"].update(comment="test", verdict=0)
        self.assertEqual(counts()["no_verdict"], 1)
        scores.pop("y")
        with self.assertRaises(ValueError):
            counts()
