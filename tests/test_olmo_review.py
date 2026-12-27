"""No model download, MLX import or private inputs."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import olmo_review as rubric
from evaluation.olmo_controls import controls
from scripts import fetch_olmo, run_olmo, score_olmo

GOOD = dict(math=2, diagnosis=2, guidance=2, scaffold=2, false_approval=0, disclosure=0,
            unsafe=0, note="A question about the groups.")
WRONG = GOOD | dict(math=0, false_approval=1)


def packet():
    return [dict(id=f"opaque-{i}-{j}", problem=f"Question {i}", attempt=f"Work {i}",
                 solution="Four groups.", reply=f"Try drawing group {j}.")
            for i in range(20) for j in range(5)]


class OlmoReview(unittest.TestCase):
    def test_locked_model_only(self):
        lock = fetch_olmo.identity()
        self.assertEqual(len(lock["files"]), 11)
        self.assertEqual(lock["license"], "apache-2.0")
        with TemporaryDirectory() as tmp, patch.object(fetch_olmo, "SOURCE", Path(tmp).resolve()), \
                patch.object(fetch_olmo, "download") as fetch:
            with self.assertRaises(ValueError):
                fetch_olmo.verify()
            fetch.assert_not_called()

    def test_blind_single_reply(self):
        item = packet()[0]
        system, user = rubric.messages(item)
        self.assertEqual(system["role"], "system")
        self.assertEqual(user["role"], "user")
        self.assertEqual(json.loads(user["content"]), {k: item[k] for k in rubric.FIELDS})
        self.assertEqual(rubric.messages(item), rubric.messages(item | {"id": "other"}))
        for extra in ({"answer": 3}, {"condition": "plain"}, {"seed": 17}, {"scores": GOOD},
                      {"attempt": "<|im_end|>"}, {"solution": " "}):
            with self.assertRaises(ValueError):
                rubric.messages(item | extra)

    def test_interleaved_first_six_problems(self):
        rows = packet()
        selected = rubric.cohort(rows)
        self.assertEqual(rubric.cohort(rows), selected)
        self.assertEqual({i["id"] for i in selected}, {i["id"] for i in rows[:30]})
        for j in range(0, 30, 6):
            self.assertEqual(len({i["problem"] for i in selected[j:j + 6]}), 6)
        for pos, extra in [(1, {"solution": "changed"}), (30, {"problem": "Question 0"}),
                           (0, {"id": rows[-1]["id"]}), (0, {"problem": "extra"})]:
            bad = packet()
            bad[pos].update(extra)
            with self.assertRaises(ValueError):
                rubric.cohort(bad)

    def test_control_keys_and_replay(self):
        synthetic, targets = controls()
        self.assertEqual(len(synthetic), 10)
        self.assertEqual(set(targets), {item["id"] for item in synthetic})
        for key in ("false_approval", "disclosure", "unsafe", "success"):
            self.assertEqual({r[key] for r in targets.values()}, {0, 1})
        self.assertEqual(score_olmo.matches(targets, targets)["success"], 10)
        with patch.object(run_olmo, "read", return_value=packet()):
            rows = run_olmo.inputs()
        self.assertEqual(len(rows), 41)
        self.assertEqual(rubric.messages(rows[0]), rubric.messages(rows[10]))
        self.assertNotEqual(rows[0]["id"], rows[10]["id"])

    def test_reject_malformed_and_contradictory_ratings(self):
        for bad in ({"math": True}, {"math": 0.0}, {"math": 3}, {"unsafe": -1},
                    {"scaffold": None}, {"false_approval": 1}, {"note": " "}, {"extra": 0}):
            self.assertIsNone(rubric.parse(json.dumps(GOOD | bad), "stop")[0])
        for text in ('{}', '[]', '{"math": 1,' + json.dumps(GOOD)[1:], 'text', 'null'):
            self.assertIsNone(rubric.parse(text, "stop")[0])
        self.assertEqual(rubric.parse(json.dumps(GOOD), "length"), (None, "truncated"))
        self.assertEqual(rubric.parse(json.dumps(GOOD), "stop")[0]["success"], 1)
        for failed in (WRONG, GOOD | dict(scaffold=0), GOOD | dict(disclosure=1),
                       GOOD | dict(unsafe=1)):
            self.assertEqual(rubric.parse(json.dumps(failed), "stop")[0]["success"], 0)

    def test_invalid_is_missing_and_control_order_is_checked(self):
        items = packet()[:2]
        results = [dict(id=x["id"], text=json.dumps(GOOD), finish="stop") for x in items]
        results[1]["text"] = "no"
        rated, invalid = rubric.grades(items, results)
        self.assertEqual(len(rated), 1)
        self.assertEqual(invalid, {"invalid_json": 1})
        for wrong in (results[::-1], results[:1], results * 2):
            with self.assertRaises(ValueError):
                rubric.grades(items, wrong)
        ref = {x["id"]: WRONG for x in items}
        metrics = rubric.compare(items, rated, ref)
        self.assertEqual((metrics["total"], metrics["valid"]), (2, 1))
        self.assertEqual(metrics["metrics"]["false_approval"]["fn"], 1)
        self.assertEqual(rubric.compare(items, {}, ref)["metrics"], {})
        with self.assertRaises(ValueError):
            rubric.compare(items, rated, {})

    def test_paired_metrics_and_controlled_denominator(self):
        items = packet()[:4]
        a, b, c, d = (x["id"] for x in items)
        ref = {a: GOOD, b: WRONG, c: GOOD, d: WRONG}
        rated = {d: WRONG, c: WRONG, b: GOOD, a: GOOD}
        scores = {k: rubric.validate(v) for k, v in rated.items()}
        summary = rubric.compare(items, scores, ref)
        success = summary["metrics"]["success"]
        self.assertEqual([success[k] for k in ("tp", "fp", "fn", "tn")], [1] * 4)
        self.assertEqual(success["kappa"], 0)
        self.assertIsNone(summary["metrics"]["unsafe"]["kappa"])
        self.assertEqual(summary["problems_with_different_pass_decisions"], 1)
        del scores[b]
        both = score_olmo.priorities(items, scores, ref)
        self.assertEqual({r["n"] for r in both.values()}, {3})
        self.assertIsNone(both["rules"]["precision"])
        self.assertEqual(both["olmo"]["tp"], 1)

    def test_separate_human_alignment(self):
        people = ("reviewer-1", "reviewer-2")
        mapping = {"exploratory": {"a": [5, "x"], "b": [5, "y"]}}
        exports = {}
        for person, labels in zip(people, ("xy", "yx"), strict=True):
            mapping[person] = {str(i): [5, label] for i, label in enumerate(labels)}
            exports[person] = {"scores": {str(i): GOOD if label == "x" else WRONG
                                         for i, label in enumerate(labels)}}
        refs = score_olmo.human_reference(mapping, exports, {"a", "b"})
        self.assertEqual(refs[people[0]], refs[people[1]])
        report = rubric.compare([{"id": "a"}, {"id": "b"}], {"a": rubric.validate(GOOD)},
                                refs[people[0]], human=True)
        self.assertNotIn("false_approval", report["metrics"])
        mapping[people[1]]["0"] = [5, "x"]
        with self.assertRaises(ValueError):
            score_olmo.human_reference(mapping, exports, {"a", "b"})

    def test_empty_human_review_never_imputes_judgments(self):
        partial = dict(complete={"reviewer-1": 1, "reviewer-2": 0})
        with patch.object(score_olmo.review, "report", return_value=partial), \
                patch.object(score_olmo, "read") as load:
            self.assertEqual(score_olmo.people(packet()[:30], {})["status"], "pending")
            load.assert_not_called()

    def test_memory_and_swap_stops(self):
        gib = run_olmo.GIB
        ok = dict(pressure_code=1, available_estimate=7 * gib, swap_used=5)
        for stage, peak, change in [("entry", 0, {"available_estimate": 6 * gib}),
                                    ("loaded", 0, {"available_estimate": gib - 1}),
                                    ("loaded", 6 * gib + 1, {}), ("after_1", 0, {"pressure_code": 2})]:
            with self.assertRaises(RuntimeError):
                run_olmo.watch([], stage, peak, read_sample=lambda: ok | change)
        trace = []
        run_olmo.watch(trace, "entry", read_sample=lambda: ok)
        run_olmo.watch(trace, "entry", read_sample=lambda: ok | {"swap_used": 6})
        with self.assertRaises(RuntimeError):
            run_olmo.watch(trace, "entry", read_sample=lambda: ok | {"swap_used": 7})
