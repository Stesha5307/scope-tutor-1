"""Offline pilot tests. No real model, corpus, ratings or GPU required."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.audit_inputs import check_pair
from scripts.blind_review import prepare_packets, render
from scripts.convert_qwen import validate_files
from scripts.data_store import _read_stage
from scripts.exploratory_scores import tabulate
from scripts.fetch_qwen import check_file
from scripts.mathdial import digest
from scripts.prompt_inputs import PILOT, cases, prompt_ids, prompts, user_message
from scripts.score_review import SCALES, agreement, calibration, success


def row(i):
    return {"group_id": f"group{i}", "record_id": f"id{i}",
            "question": "How many objects?", "student_work": "I counted nine."}


def packet_fixture():
    planned = cases([row(i) for i in range(PILOT["sample_groups"])])
    solutions = {str(i): "Private worked example" for i, _, _ in planned}
    replies = [{"case": i, "condition": label, "text": "What if you count again?",
                "record_id": r["record_id"], "seed": seed}
               for i, r, seed in planned for label in prompts()]
    return replies, planned, solutions


class InputTest(unittest.TestCase):
    def test_only_visible_fields_applied(self):
        original = row(42)
        other = dict(original, turns=[{"role": "assistant", "content": "leak"}],
                     ground_truth="secret", teacher_described_confusion="mistake")
        self.assertEqual(user_message(original), user_message(other))
        self.assertNotIn("id42", user_message(original))
        self.assertNotIn("group42", user_message(original))
        with self.assertRaises(ValueError):
            check_pair(other, {})
        for marker in ("<|im_start|>", "(generic)", "|EOM|", "Teacher:", "<think>", "####"):
            with self.assertRaises(ValueError):
                user_message(dict(original, student_work=marker))

    def test_role_check_and_repeated_student_work(self):
        r = dict(row(8), student_work="Already here. " * 5)
        ref = dict(r, ground_truth="answer", turns=[
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": r["student_work"]},
        ])
        self.assertEqual(check_pair(r, ref), 1)
        with self.assertRaises(ValueError):
            check_pair(r, dict(ref, ground_truth=r["student_work"]))
        ref["turns"][0]["content"] = r["student_work"]
        with self.assertRaises(ValueError):
            check_pair(r, ref)

    def test_unexpected_system_text_is_rejected(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return "I am an implicit system prompt"
        with self.assertRaises(ValueError):
            prompt_ids(Tokenizer(), row(3), None)

    def test_reference_scope(self):
        for stage, name in (("selection", "references.jsonl"), ("test", "records.jsonl"),
                            ("prompt", "../selection/records.jsonl"), ("train", "references.jsonl")):
            with self.assertRaises(PermissionError):
                _read_stage(Path("."), stage, name)

    def test_unique_balanced_deterministic_cases(self):
        rows = [row(i) for i in range(40)]
        rows.append(dict(row(1), record_id="other"))
        chosen = cases(rows)
        self.assertEqual(chosen, cases(rows[::-1]))
        self.assertEqual(len({r["group_id"] for _, r, _ in chosen}), 24)
        self.assertEqual(Counter(s for _, _, s in chosen), {101: 8, 102: 8, 103: 8})


class CheckpointTest(unittest.TestCase):
    def test_integrity_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            file = base / "weights"
            file.write_bytes(b"abc")
            expected = digest(b"abc")
            entry = {"size": 3, "lfs": {"sha256": expected}}
            self.assertEqual(check_file(file, entry), expected)
            validate_files(base, {"weights": expected})
            file.write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                check_file(file, entry)
            with self.assertRaises(ValueError):
                validate_files(base, {"weights": expected})
            with self.assertRaises(ValueError):
                validate_files(base, {})


class ReviewTest(unittest.TestCase):
    def test_hide_identity_and_separate_repeated_questions(self):
        packets, mapping = prepare_packets(*packet_fixture(), "example")
        for reviewer, items in packets.items():
            self.assertEqual(len(items), 72)
            self.assertTrue(all(set(item) == {"id", "problem", "attempt", "reply", "solution"}
                                for item in items))
            order = [mapping[reviewer][item["id"]][0] for item in items]
            self.assertEqual(len(set(order[:30])), 10)
            self.assertFalse(any(a == b for a, b in zip(order, order[1:])))
        self.assertNotEqual(list(mapping["reviewer-1"].values()), list(mapping["reviewer-2"].values()))

    def test_no_executable_content_from_data(self):
        html = render([{"reply": "</script><script>unexpected()"}], "reviewer-1")
        self.assertNotIn("<script>unexpected", html)
        self.assertNotIn("/*PACKET*/null", html)

    def test_pairing(self):
        responses, plan, solutions = packet_fixture()
        with self.assertRaises(ValueError):
            prepare_packets(responses[1:], plan, solutions, "run")
        responses[0]["seed"] = 0
        with self.assertRaises(ValueError):
            prepare_packets(responses, plan, solutions, "run")

    def test_success_and_agreement(self):
        good = {name: int(top == 2) for name, top in SCALES.items()}
        good["math"] = 2
        self.assertTrue(success(good))
        for field in SCALES:
            self.assertFalse(success(good | {field: int(SCALES[field] == 1)}))
        with self.assertRaises(ValueError):
            success({"math": 2})
        self.assertIsNone(agreement([1], [1])["kappa"])
        self.assertEqual(agreement([1, 0], [0, 1])["kappa"], -1)
        _, mapping = prepare_packets(*packet_fixture(), "synthetic")
        decoded = json.loads(json.dumps(mapping))
        files = [{"reviewer": name, "scores": {code: good for code in list(decoded[name])[:30]}}
                 for name in ("reviewer-1", "reviewer-2")]
        self.assertTrue(calibration(files, decoded)["meets_target"])
        files[1]["scores"].popitem()
        with self.assertRaises(ValueError):
            calibration(files, decoded)

    def test_exploratory_scoring_requires_all_paired_replies(self):
        packets, mapping = prepare_packets(*packet_fixture(), "example")
        items, arms = packets["exploratory"], mapping["exploratory"]
        good = {"math": 2, "diagnosis": 1, "guidance": 1, "scaffold": 1,
                "disclosure": 0, "unsafe": 0}
        ratings = {code: good | {"disclosure": int(arm == "plain")}
                   for code, (_, arm) in arms.items()}
        scores = tabulate(items, ratings, arms)
        self.assertEqual(scores["plain"]["success"], 0)
        self.assertEqual(scores["hint"]["gained_vs_plain"], 24)
        ratings.popitem()
        with self.assertRaises(ValueError):
            tabulate(items, ratings, arms)
