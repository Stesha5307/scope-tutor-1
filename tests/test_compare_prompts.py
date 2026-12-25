"""Practice comparison on invented scores. No archived packets or model required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import compare_prompts as compare
from scripts.mathdial import digest, encode
from scripts.score_review import success


def outcome(passed, disclosed=0):
    return {"success": passed, "disclosure": disclosed}


class PromptComparisons(unittest.TestCase):
    def test_order_and_exact_pairing(self):
        scores = {"x": 1, "y": 2, "z": 3, "t": 4}
        mapping = {"t": (7, "b"), "x": (2, "a"), "z": (7, "a"), "y": (2, "b")}
        self.assertEqual(compare.by_case(scores, mapping), [{"a": 1, "b": 2}, {"a": 3, "b": 4}])
        for bad in ({"t": (7, "a")}, {"t": (8, "b")}, {"q": (2, "b")}):
            with self.assertRaises(ValueError):
                compare.by_case(scores, mapping | bad)

    def test_pair_direction_and_overlap(self):
        cases = [{"a": outcome(a), "b": outcome(b)}
                 for a, b in [(0, 1), (1, 0), (1, 1), (1, 0), (0, 0)]]
        self.assertEqual(compare.matched(cases, "success")["a/b"],
                         dict(both=1, left_only=2, right_only=1, neither=1))

    def test_omit_same_problem_and_exclude_control(self):
        cases = [dict(a=outcome(1), b=outcome(0, 1), plain=outcome(1)),
                 dict(a=outcome(0), b=outcome(1), plain=outcome(1)),
                 dict(a=outcome(0), b=outcome(0), plain=outcome(1))]
        result = compare.sensitivity(cases, dict(a=80, b=20, plain=0))
        self.assertEqual(result, {"a": dict(top_or_tied=2, first_after_tiebreak=2),
                                  "b": dict(top_or_tied=2, first_after_tiebreak=1)})

    def test_exact_ties_use_length_then_name(self):
        cases = [dict(a=outcome(1), b=outcome(1), c=outcome(1))] * 3
        result = compare.sensitivity(cases, dict(a=40, b=20, c=20))
        self.assertEqual(result["b"], dict(top_or_tied=3, first_after_tiebreak=3))

    def test_good_hint_can_still_be_misleading(self):
        row = dict(math=2, diagnosis=1, guidance=2, scaffold=1, disclosure=0,
                   false_approval=0, unsafe=0)
        rows = [row, dict(row, math=0, false_approval=1), dict(row, math=1),
                dict(row, math=0, disclosure=1), dict(row, guidance=1, scaffold=2)]
        result = compare.guidance([dict(r, success=success(r)) for r in rows])
        self.assertEqual(result["guidance"], dict(n=4, math_0_1_2=[2, 1, 1],
                                                  false_approval=1, disclosure=1, success=1))
        self.assertEqual(result["scaffold"]["n"], 1)
        self.assertEqual(result["only_math_fell_short"], 2)

    def test_omit_whole_scripted_problem(self):
        rows = [dict(a=1, b=0)] * 3 + [dict(a=0, b=1)] * 2 + [dict(a=0, b=0)] * 4
        report = compare.step_consistency(rows)
        self.assertEqual(report["all_three"], dict(a=1, b=0))
        self.assertEqual(report["omit_one_problem_difference_range"]["a/b"], [-2, 3])
        with self.assertRaises(ValueError):
            compare.step_consistency(rows[:-1])

    def test_mixed_or_missing_verdict_is_never_clear_approval(self):
        cases = [{"arm": {"verdict": n}} for n in [1, 1, 3, 1, 1, 0, 2, 1, 1, 2, 2, 3]]
        self.assertEqual(compare.verdict_pairs(cases)["arm"],
                         dict(approved_both=1, challenged_wrong_approved_correct=1))
        with self.assertRaises(ValueError):
            compare.verdict_pairs(cases[:-1])

    def test_archived_positions_are_bound_to_seeds_and_records(self):
        records = [dict(case=i, condition="plain", seed=101, record_id=str(i)) for i in range(20)]
        plan = [(i, {"record_id": str(i)}, 101) for i in range(20)]
        protocol = compare.short_study.fingerprint(plan)
        self.assertEqual(compare.short_plan(records[::-1], protocol), plan)
        for change in (dict(seed=102), dict(record_id="3"), dict(case=5)):
            with self.assertRaises(ValueError):
                compare.short_plan([records[0] | change, *records[1:]], protocol)

    def test_reject_changed_archive_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(compare, "BASE", Path(tmp)):
            root = Path(tmp, "short")
            (root / "run").mkdir(parents=True)
            (root / "review").mkdir()
            audit = encode({"protocol": {}})
            manifest = encode({"audit": digest(audit), "protocol": {}})
            response = encode({"text": "What is missing?", "finish": "stop"})
            packet = encode([])
            ratings = encode({"packet_sha256": digest(packet), "scores": {}})
            pins = dict(manifest=digest(manifest), responses=digest(response), ratings=digest(ratings))
            summary = encode(dict(responses_sha256=pins["responses"], ratings_sha256=pins["ratings"]))
            files = {"input-audit.json": audit, "run/manifest.json": manifest,
                     "run/responses.jsonl": response, "review/ai-ratings.json": ratings,
                     "review/exploratory.json": packet, "review/ai-summary.json": summary}
            for path, data in files.items():
                (root / path).write_bytes(data)
            compare.archive("short", pins)
            for path, data in files.items():
                with self.subTest(path=path), self.assertRaises(ValueError):
                    replacement = b"{}" if path.startswith("review/ai-summary") else data + b" "
                    (root / path).write_bytes(replacement)
                    compare.archive("short", pins)
                (root / path).write_bytes(data)
