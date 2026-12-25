"""Simulated resource readings and driver events. No device or host probes."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from unittest.mock import Mock

from training.batches import Turn
from training.pilot_guard import (
    Guard, PEAK_LIMIT, PilotStop, RELOAD_TOLERANCE, TARGET, check_entry, run_guarded,
)


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
TURNS = tuple(Turn(f"g{i}", f"r{i}", 1, 202 + 10 * i, 3 + i, False) for i in range(32))


def reading(seconds, **changes):
    return dict(utc=(START + timedelta(seconds=seconds)).isoformat(),
                total_bytes=24 * 2**30, available_estimate=TARGET,
                pressure_code=1, swap_total=1024, swap_used=0) | changes


class Sensors:
    """Advance a synthetic clock between samples and during requested waits."""

    def __init__(self):
        self.elapsed = 0
        self.waits = []
        self.fields = {}
        self.peak = 0
        self.guard = Guard(lambda: self.peak, read=self.read, wait=self.wait,
                           clock=lambda: START + timedelta(seconds=self.elapsed))

    def read(self):
        self.elapsed += 0.01
        return reading(self.elapsed, **self.fields)

    def wait(self, seconds):
        self.waits.append(seconds)
        self.elapsed += seconds


def driver():
    fake = Mock(spec=["load", "accumulate", "update", "verify"])
    fake.load.return_value = (32, 655360, 904)
    fake.accumulate.side_effect = lambda item: (0.25, item.turn.teacher_tokens, True)
    fake.update.side_effect = [(i, True, True) for i in range(1, 5)]
    fake.verify.return_value = (True, True, RELOAD_TOLERANCE)
    return fake


class EntryTests(unittest.TestCase):
    def test_timely_consistent_observations_required(self):
        samples = [reading(t) for t in (0, 2, 4)]
        now = START + timedelta(seconds=4)
        check_entry(samples, now)
        for times in ((0, 2), (0, 0, 4), (0, 3, 2), (-6, 2, 4), (0, 2, 5), (-6, -4, -2)):
            with self.subTest(times=times), self.assertRaises(PilotStop):
                check_entry([reading(t) for t in times], now)
        for fields in (
            {"utc": "invalid"}, {"utc": "2026-01-01T00:00:02"},
            {"total_bytes": 20 * 2**30}, {"available_estimate": TARGET - 1},
            {"available_estimate": 25 * 2**30}, {"swap_used": -1}, {"swap_used": 1025},
            {"pressure_code": True}, {"pressure_code": 2}, {"pressure_code": 4},
            {"pressure_code": 3}, {"swap_total": None},
        ):
            with self.subTest(fields=fields), self.assertRaises(PilotStop):
                check_entry([samples[0], samples[1] | fields, samples[2]], now)

    def test_entry_blocks_before_load(self):
        for fields in ({"available_estimate": TARGET - 1}, {"pressure_code": 2},
                       {"pressure_code": 4}, {"pressure_code": 99}):
            sensors, fake = Sensors(), driver()
            sensors.fields = fields
            with self.subTest(fields=fields), self.assertRaises(PilotStop):
                run_guarded(TURNS, fake, sensors.guard)
            fake.load.assert_not_called()
        sensors, fake = Sensors(), driver()
        sensors.guard.read = Mock(side_effect=PermissionError("counter unavailable"))
        with self.assertRaises(PilotStop):
            run_guarded(TURNS, fake, sensors.guard)
        fake.load.assert_not_called()

    def test_two_consecutive_swap_increases(self):
        now = START + timedelta(seconds=4)
        check_entry([reading(0), reading(2, swap_used=1), reading(4, swap_used=1)], now)
        with self.assertRaises(PilotStop):
            check_entry([reading(0), reading(2, swap_used=1), reading(4, swap_used=2)], now)
        sensors = Sensors()
        sensors.guard.enter()
        sensors.fields["swap_used"] = 1
        sensors.guard.check("loaded")
        sensors.fields["swap_used"] = 2
        with self.assertRaises(PilotStop):
            sensors.guard.check("before_step")


class MonitorTests(unittest.TestCase):
    def test_entry_target_is_not_an_in_run_floor(self):
        sensors = Sensors()
        sensors.guard.enter()
        sensors.fields["available_estimate"] = TARGET - 1
        sensors.peak = PEAK_LIMIT
        sensors.guard.check("loaded")
        sensors.peak += 1
        with self.assertRaises(PilotStop):
            sensors.guard.check("before_step")

    def test_retry_warning_once_and_stop_immediately_on_critical(self):
        for codes, stop in (((2, 1), False), ((2, 2), True), ((2, 4), True), ((4,), True)):
            with self.subTest(codes=codes):
                sensors = Sensors()
                sensors.guard.enter()
                sensors.waits.clear()
                readings = iter(codes)
                sensors.guard.read = lambda: sensors.read() | {"pressure_code": next(readings)}
                if stop:
                    with self.assertRaises(PilotStop):
                        sensors.guard.check("loaded")
                else:
                    sensors.guard.check("loaded")
                self.assertEqual(sensors.waits, [2] if codes[0] == 2 else [])
                self.assertEqual(tuple(s["pressure_code"] for s in sensors.guard.trace[3:]), codes)

    def test_stale_missing_or_inconsistent_telemetry_after_entry(self):
        for fields, peak in (({"utc": START.isoformat()}, 2), ({"pressure_code": 0}, 2),
                             ({"total_bytes": 20 * 2**30}, 2), ({}, None), ({}, 0)):
            with self.subTest(fields=fields, peak=peak):
                sensors = Sensors()
                sensors.peak = 1
                sensors.guard.enter()
                sensors.wait(6)
                sensors.fields, sensors.peak = fields, peak
                with self.assertRaises(PilotStop):
                    sensors.guard.check("loaded")


class BoundedRunTests(unittest.TestCase):
    def test_exactly_four_updates_with_eight_contributions_each(self):
        sensors, fake = Sensors(), driver()
        boundaries = []

        def update():
            boundaries.append(fake.accumulate.call_count)
            return len(boundaries), True, True

        fake.update.side_effect = update
        run_guarded(TURNS, fake, sensors.guard)
        self.assertEqual(boundaries, [8, 16, 24, 32])
        items = [call.args[0] for call in fake.accumulate.call_args_list]
        self.assertEqual(tuple(item.turn for item in items), TURNS)
        self.assertTrue(all(item.coefficient == Fraction(1, 8) for item in items))
        fake.load.assert_called_once_with()
        fake.verify.assert_called_once_with()
        self.assertEqual((sensors.guard.steps, sensors.guard.updates), (32, 4))
        stages = [s["stage"] for s in sensors.guard.trace]
        window = ["before_step", "after_step"] * 8 + ["before_update", "after_update"]
        self.assertEqual(stages, ["entry"] * 3 + ["loaded"] + window * 4
                         + ["before_verify", "after_verify"])
        with self.assertRaises(PilotStop):
            run_guarded(TURNS, fake, sensors.guard)
        fake.load.assert_called_once_with()

    def test_invalid_workload_or_load_counts(self):
        for turns in (TURNS[:-1], TURNS[::-1], TURNS[:-1] + (TURNS[0],),
                      TURNS[:-1] + (replace(TURNS[-1], depth=True),),
                      TURNS[:-1] + (replace(TURNS[-1], record_id="r0", depth=2),),
                      TURNS[:-1] + (replace(TURNS[-1], length=513),)):
            fake = driver()
            with self.assertRaises(PilotStop):
                run_guarded(turns, fake, Sensors().guard)
            fake.load.assert_not_called()
        for counts in ((32, 655360, 903), (32.0, 655360, 904)):
            fake = driver()
            fake.load.return_value = counts
            with self.assertRaises(PilotStop):
                run_guarded(TURNS, fake, Sensors().guard)
            fake.accumulate.assert_not_called()

    def test_counter_and_loss_types(self):
        turns = (replace(TURNS[0], teacher_tokens=1), *TURNS[1:])
        for loss, count in ((True, 1), (-0.1, 1), (1, True), (1, 1.0)):
            with self.subTest(loss=loss, count=count):
                fake = driver()
                fake.accumulate.side_effect = [(loss, count, True)]
                with self.assertRaises(PilotStop):
                    run_guarded(turns, fake, Sensors().guard)
                fake.update.assert_not_called()

    def test_invalid_microstep_never_flushes_partial_window(self):
        for loss, offset, ok in ((float("nan"), 0, True), (float("inf"), 0, True),
                                 (1, 0, False), (1, 1, True)):
            with self.subTest(loss=loss, offset=offset, ok=ok):
                fake = driver()
                fake.accumulate.side_effect = [
                    (1, t.teacher_tokens, True) for t in TURNS[:12]
                ] + [(loss, TURNS[12].teacher_tokens + offset, ok)]
                with self.assertRaises(PilotStop):
                    run_guarded(TURNS, fake, Sensors().guard)
                self.assertEqual(fake.accumulate.call_count, 13)
                fake.update.assert_called_once_with()
                fake.verify.assert_not_called()

    def test_lost_telemetry_just_before_update_stops_complete_window(self):
        sensors, fake = Sensors(), driver()

        def read():
            guard = sensors.guard
            if guard.steps == 8 and guard.trace[-1]["stage"] == "after_step":
                raise OSError("counter missing")
            return sensors.read()

        sensors.guard.read = read
        with self.assertRaises(PilotStop):
            run_guarded(TURNS, fake, sensors.guard)
        self.assertEqual(fake.accumulate.call_count, 8)
        fake.update.assert_not_called()
        fake.verify.assert_not_called()

    def test_bad_optimizer_state_or_index_stops_further_steps(self):
        for status in ((2, True, True), (True, True, True), (1.0, True, True),
                       (1, False, True), (1, True, False)):
            with self.subTest(status=status):
                fake = driver()
                fake.update.side_effect = [status]
                with self.assertRaises(PilotStop):
                    run_guarded(TURNS, fake, Sensors().guard)
                self.assertEqual(fake.accumulate.call_count, 8)
                fake.update.assert_called_once_with()
                fake.verify.assert_not_called()

    def test_reject_changed_base_inert_adapter_or_reload_difference(self):
        for result in ((False, True, 0), (True, False, 0), (True, True, float("nan")),
                       (True, True, False), (True, True, -1), (True, True, 2 * RELOAD_TOLERANCE)):
            with self.subTest(result=result):
                fake = driver()
                fake.verify.return_value = result
                with self.assertRaises(PilotStop):
                    run_guarded(TURNS, fake, Sensors().guard)
                self.assertEqual(fake.update.call_count, 4)
                fake.verify.assert_called_once_with()
