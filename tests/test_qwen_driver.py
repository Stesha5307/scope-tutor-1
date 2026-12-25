"""CPU checks of the model boundary. No MLX, host samples or MathDial reads."""

import unittest
from dataclasses import replace
from math import prod
from pathlib import Path
from unittest.mock import Mock

from scripts.pilot_fixtures import tiny_batches
from tests.test_pilot_fixtures import WordTokenizer
from tests.test_pilot_guard import Sensors, TURNS, driver
from training.pilot_guard import PilotStop, run_guarded, run_tiny_fixture
from training.qwen_driver import QwenDriver, shapes, validate_batches


class QwenBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batches = tiny_batches(WordTokenizer())

    def test_architectures_have_distinct_adapter_layouts(self):
        for fixture, count, size in ((True, 8, 7168), (False, 32, 655360)):
            expected = shapes(fixture)
            self.assertEqual(len(expected), count)
            self.assertEqual(sum(map(prod, expected.values())), size)
            for name in expected:
                self.assertRegex(name, r"^model\.layers\.\d+\.self_attn\.[qv]_proj\.lora_[ab]$")

    def test_fixture_never_satisfies_full_model_counts_and_vice_versa(self):
        for run, wrong in ((run_guarded, (8, 7168, 54)), (run_tiny_fixture, (32, 655360, 904))):
            fake = driver()
            fake.load.return_value = wrong
            with self.assertRaises(PilotStop):
                run(TURNS, fake, Sensors().guard)
            fake.accumulate.assert_not_called()
            fake.update.assert_not_called()
            fake.verify.assert_not_called()

    def test_bad_host_cannot_reach_model_factory(self):
        factory = Mock()
        instance = QwenDriver(factory, self.batches, Path("."), fixture=True)
        sensors = Sensors()
        sensors.fields["pressure_code"] = 4
        with self.assertRaises(PilotStop):
            run_tiny_fixture(instance.turns, instance, sensors.guard)
        factory.assert_not_called()
        self.assertIsNone(instance.model)
        self.assertEqual(instance.updates, 0)

    def test_reject_mismatched_batch_metadata_before_loading(self):
        first, *others = self.batches
        turn, = first.turns
        for bad in (replace(turn, length=turn.length + 1), replace(turn, excluded=True),
                    replace(turn, teacher_tokens=turn.teacher_tokens + 1),
                    replace(turn, group_id=others[0].turns[0].group_id)):
            with self.assertRaises(PilotStop):
                validate_batches([replace(first, turns=(bad,)), *others], 512)
        with self.assertRaises(PilotStop):
            validate_batches(others, 512)
        with self.assertRaises(PilotStop):
            validate_batches(self.batches, 1)
        with self.assertRaises(PilotStop):
            validate_batches([replace(first, turns=(turn, turn)), *others], 512)
