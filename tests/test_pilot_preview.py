"""Synthetic tests for local preview and host checks. No files or MLX calls."""

import unittest
from dataclasses import replace

from scripts.audit_targets import REQUEST
from scripts.pilot_readiness import assess
from scripts.prepare_pilot import describe, verify_targets
from tests.test_pilot_guard import Sensors, TURNS
from tests.test_teacher_pipeline import ByteTokenizer, row
from training.batches import Turn
from training.examples import render, teacher_chats
from training.pilot_guard import TARGET


class PreviewTests(unittest.TestCase):
    def test_selected_target_includes_history_but_scores_only_teacher(self):
        data, tok = row(), ByteTokenizer()
        system = "Ask for units."
        chat = list(teacher_chats(data, system, REQUEST))[1][1]
        example = render(tok, chat)
        turn = Turn(data["group_id"], data["record_id"], 2, len(example.tokens),
                    len(example.teacher), False)
        expected = verify_targets([data], [turn], tok, system)
        self.assertEqual(len(expected), 64)
        data["turns"][-1]["content"] = "A different future reply"
        self.assertEqual(verify_targets([data], [turn], tok, system), expected)
        data["turns"][1]["content"] = "New"
        self.assertNotEqual(verify_targets([data], [turn], tok, system), expected)
        for bad in (replace(turn, length=1), replace(turn, group_id="other"),
                    replace(turn, teacher_tokens=2)):
            with self.assertRaises(ValueError):
                verify_targets([data], [bad], tok, system)

    def test_workload_description_checks_order_and_anonymity(self):
        report = describe(TURNS, TURNS)
        self.assertEqual(report["groups"], 32)
        self.assertEqual(report["substitutions"], 0)
        self.assertEqual(len(report["windows"]), 4)
        for w in report["windows"]:
            self.assertEqual(set(w), {"depths", "lengths", "teacher_tokens", "coefficient"})
            self.assertEqual(len(w["lengths"]), 8)
            self.assertEqual(w["coefficient"], "1/8")
        with self.assertRaises(ValueError):
            describe(TURNS, tuple(reversed(TURNS)))

    def test_positive_and_negative_host_checks_cannot_enable_training(self):
        for available, ok in ((TARGET, True), (TARGET - 1, False)):
            sensors = Sensors()
            sensors.fields["available_estimate"] = available
            result = assess(sensors.guard)
            self.assertEqual(result["memory_check_passed"], ok)
            self.assertFalse(result["launch_supported"])
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertEqual(len(result["readings"]), 3)

    def test_monitor_failure_returns_a_closed_status(self):
        sensors = Sensors()
        sensors.guard.read = lambda: {}
        result = assess(sensors.guard)
        self.assertFalse(result["memory_check_passed"])
        self.assertTrue(result["memory_stop"])
        self.assertFalse(result["launch_supported"])
