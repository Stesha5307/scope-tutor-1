"""Bounded pilot control and resource policy, independent of model loading."""

import math
import time
from datetime import datetime, timezone
from fractions import Fraction

from scripts.check_headroom import TARGET, sample
from training.pilot_workload import choose
from training.weighted_loss import Contribution

PEAK_LIMIT = 12 * 2**30
RELOAD_TOLERANCE = 1e-5


class PilotStop(RuntimeError):
    """Abandon this run, including any partial accumulation."""


def _reading(row):
    fields = ("total_bytes", "available_estimate", "swap_total", "swap_used", "pressure_code")
    if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in fields):
        raise PilotStop("missing or invalid counters")
    if (not 0 <= row["available_estimate"] <= row["total_bytes"] or row["total_bytes"] <= 0
            or not 0 <= row["swap_used"] <= row["swap_total"]):
        raise PilotStop("impossible memory counter")
    if row["pressure_code"] not in (1, 2, 4):
        raise PilotStop("unknown memory pressure")
    try:
        stamp = datetime.fromisoformat(row["utc"])
    except (KeyError, ValueError, TypeError) as exc:
        raise PilotStop("invalid sample time") from exc
    if stamp.tzinfo is None:
        raise PilotStop("missing sample timezone")
    return stamp


def check_entry(samples, now):
    """Evaluate three observations against the supplied decision time."""
    if len(samples) != 3:
        raise PilotStop("need three entry samples")
    times = [_reading(s) for s in samples]
    if (any(not 1 <= (b - a).total_seconds() <= 5 for a, b in zip(times, times[1:]))
            or not 0 <= (now - times[-1]).total_seconds() <= 5):
        raise PilotStop("stale or mistimed entry samples")
    if len({s["total_bytes"] for s in samples}) != 1:
        raise PilotStop("inconsistent host memory")
    if any(s["available_estimate"] < TARGET for s in samples):
        raise PilotStop("below entry headroom")
    if any(s["pressure_code"] != 1 for s in samples):
        raise PilotStop("pressure above normal at entry")
    if samples[0]["swap_used"] < samples[1]["swap_used"] < samples[2]["swap_used"]:
        raise PilotStop("successive swap increases")


class Guard:
    """Use once. Sample between synchronized operations, including before each update."""

    def __init__(self, peak, *, read=sample, clock=lambda: datetime.now(timezone.utc), wait=time.sleep):
        self.read, self.peak, self.clock, self.wait = read, peak, clock, wait
        self.trace = []
        self.steps = self.updates = 0

    def _sample(self, stage):
        try:
            row = self.read()
            peak = self.peak()
        except Exception as exc:
            raise PilotStop("telemetry unavailable") from exc
        stamp = _reading(row)
        if (type(peak) is not int or peak < 0
                or not 0 <= (self.clock() - stamp).total_seconds() <= 5):
            raise PilotStop("invalid or stale telemetry")
        if self.trace:
            prev = self.trace[-1]
            if (stamp <= datetime.fromisoformat(prev["utc"])
                    or prev["total_bytes"] != row["total_bytes"] or peak < prev["mlx_peak"]):
                raise PilotStop("inconsistent telemetry")
        self.trace.append(dict(row, stage=stage, mlx_peak=peak, steps=self.steps, updates=self.updates))
        if peak > PEAK_LIMIT:
            raise PilotStop("MLX peak exceeded")
        if row["pressure_code"] == 4:
            raise PilotStop("critical memory pressure")
        if len(self.trace) >= 3 and self.trace[-3]["swap_used"] < self.trace[-2]["swap_used"] < row["swap_used"]:
            raise PilotStop("successive swap increases")
        return row["pressure_code"]

    def enter(self):
        if self.trace:
            raise PilotStop("use a fresh guard for each attempt")
        for i in range(3):
            if i:
                self.wait(2)
            self._sample("entry")
        check_entry(self.trace, self.clock())

    def check(self, stage):
        if self._sample(stage) == 2:
            self.wait(2)
            if self._sample(stage) == 2:
                raise PilotStop("sustained memory warning")


def run_guarded(turns, driver, guard):
    """The 4B pilot requires the original verified layout."""
    _run(turns, driver, guard, (32, 655360, 904))


def run_tiny_fixture(turns, driver, guard):
    """Only for the disposable two-layer Qwen3 exercise."""
    _run(turns, driver, guard, (8, 7168, 54))


def _run(turns, driver, guard, expected):
    """Run the bounded sequence on a supplied driver. No built-in model or training CLI.

    Driver operations must synchronize before returning. A raised exception always
    abandons the window. The caller owns cleanup and must retain the failure trace.
    """
    turns = tuple(turns)
    try:
        choose(turns)
    except ValueError as exc:
        raise PilotStop("invalid workload") from exc
    if len(turns) != 32 or any(a.length > b.length for a, b in zip(turns, turns[1:])):
        raise PilotStop("invalid workload")
    guard.enter()
    counts = driver.load()
    if counts != expected or any(type(n) is not int for n in counts):
        raise PilotStop("unexpected adapter or frozen tensor counts")
    guard.check("loaded")
    for turn in turns:
        guard.check("before_step")
        loss, token_count, gradients_ok = driver.accumulate(Contribution(turn, Fraction(1, 8)))
        guard.steps += 1
        if (type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0
                or gradients_ok is not True or type(token_count) is not int
                or token_count != turn.teacher_tokens):
            raise PilotStop("invalid loss, gradients or teacher count")
        guard.check("after_step")
        if guard.steps % 8 == 0:
            guard.check("before_update")
            index, parameters_ok, moments_ok = driver.update()
            guard.updates += 1
            if (type(index) is not int or index != guard.updates
                    or parameters_ok is not True or moments_ok is not True):
                raise PilotStop("invalid optimizer step or state")
            guard.check("after_update")
    guard.check("before_verify")
    base_ok, changed, delta = driver.verify()
    if (base_ok is not True or changed is not True or type(delta) not in (int, float)
            or not 0 <= delta <= RELOAD_TOLERANCE):
        raise PilotStop("base, adapter or reload mismatch")
    guard.check("after_verify")
