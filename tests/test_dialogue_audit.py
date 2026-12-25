"""Synthetic coverage and provenance checks. No real dialogue or model access."""

import tempfile
import unittest
from pathlib import Path

from scripts.audit_openings import sample
from scripts.dialogue_report import agreement, openings, stats, validate
from scripts.dialogue_sample import SEED, packet, save, select
from scripts.mathdial import digest, encode, key
from scripts.opening_sensitivity import compare


def example(i):
    return {"record_id": f"d{i}", "group_id": f"g{i}", "question": "How many?",
            "student_work": "Five", "turns": [
                {"role": "assistant", "content": "Hi Sam, walk me through your solution."},
                {"role": "user", "content": "I added."},
                {"role": "assistant", "content": "Why add?"}]}


class DialogueAuditTests(unittest.TestCase):
    def test_next_groups_are_distinct_and_stable(self):
        rows = [example(i) for i in range(8)]
        rows.append(dict(example(10), group_id="g0"))
        chosen = select(rows, 4)
        self.assertEqual(chosen, select(rows[::-1], 4))
        previous = {r["id"] for r in sample(rows, 4)}
        self.assertTrue(previous.isdisjoint(r["record_id"] for r in chosen))
        self.assertEqual(len({r["group_id"] for r in chosen}), 4)
        with self.assertRaises(ValueError):
            select(rows, 5)
        with self.assertRaises(ValueError):
            select(rows + rows, 4)

    def test_same_content_shuffled_no_grading_fields_or_source_ids(self):
        rows = [dict(example(i), ground_truth="forbidden") for i in range(8)]
        a, b = packet(rows, "alpha"), packet(rows, "beta")
        self.assertNotEqual(a, b)
        self.assertEqual({r["id"]: r for r in a}, {r["id"]: r for r in b})
        self.assertEqual(set(a[0]), {"id", "problem", "work", "exchanges"})
        self.assertNotIn("forbidden", str(a))
        self.assertEqual(len(a[0]["exchanges"]), 2)
        self.assertNotIn("student", a[0]["exchanges"][1])
        rows[0]["turns"][0]["role"] = "user"
        with self.assertRaises(ValueError):
            packet(rows, "alpha")

    def test_annotation_identity_and_lengths(self):
        items = packet([example(3)], "alpha")
        good = {"codes": "GR", "name": 1, "note": "Opening generic"}
        code = items[0]["id"]
        report = {"packet_sha256": digest(encode(items)), "reviewer": "alpha",
                  "labels": {code: good}}
        labels = validate(items, report, "alpha")
        self.assertEqual(openings(items, labels)["both"], 1)
        for change in ({"reviewer": "beta"}, {"packet_sha256": "wrong"}, {"labels": {}}):
            with self.assertRaises(ValueError):
                validate(items, report | change, "alpha")
        for change in ({"codes": "I"}, {"codes": "GRR"}, {"codes": "GX"}, {"name": True},
                       {"name": 2}, {"note": " "}):
            with self.assertRaises(ValueError):
                validate(items, report | {"labels": {code: good | change}}, "alpha")

    def test_counts_are_paired_by_turn_and_dialogue(self):
        a = {"x": {"codes": "GICRA", "name": 1}, "y": {"codes": "ARI", "name": 0}}
        b = {"y": {"codes": "AOI", "name": 0}, "x": {"codes": "GICRA", "name": 0}}
        length = {"x": [11, 50, 70, 85, 100], "y": [15, 20, 45]}
        self.assertEqual(stats(a, length)["in_order"], 1)
        self.assertEqual(stats(a, length, 85)["in_order"], 0)
        self.assertEqual(stats(a, length, 85)["by_dialogue"]["R"], 2)
        self.assertEqual(stats(a, length, 50)["by_turn"]["R"], 1)
        self.assertEqual(agreement(a, b)["turn_matches"], 7)
        self.assertEqual(agreement(a, b)["both_R"], 1)
        self.assertEqual(agreement(a, b)["name_matches"], 1)
        with self.assertRaises(ValueError):
            stats(a, length | {"x": [10]})

    def test_whole_dialogue_removal_loses_later_turns(self):
        rows = [example(1)]
        code = key(SEED, "dialogue-review", "d1")[:16]
        labels = {"alpha": {code: {"codes": "GR"}}}
        result = compare(rows, {code: [200, 600]}, labels, 1024)
        self.assertEqual(result["all"]["turns"], 2)
        self.assertEqual(result["omit_opening"]["sample_R"]["alpha"], 1)
        self.assertEqual(result["omit_dialogue"]["groups"], 0)
        self.assertEqual(compare(rows, {code: [200, 600]}, labels, 512)["omit_opening"]["groups"], 0)
        self.assertEqual(rows, [example(1)])

    def test_preserve_originals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.json"
            save(path, {"turns": 6})
            save(path, {"turns": 6})
            with self.assertRaises(ValueError):
                save(path, {"turns": 7})
            self.assertEqual(path.read_bytes(), encode({"turns": 6}))
