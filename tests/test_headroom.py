"""Test planning summaries with invented samples and no host reads."""

import unittest

from scripts.check_headroom import TARGET, summarize


def reading(free=TARGET, swap=0):
    return dict(available_estimate=free, total_bytes=2 * TARGET, swap_used=swap,
                swap_total=10, pressure_code=1)


class HeadroomTests(unittest.TestCase):
    def test_target_and_low_sample(self):
        self.assertTrue(summarize([reading()] * 3)["all_at_or_above_target"])
        report = summarize([reading(), reading(TARGET - 1), reading(TARGET + 1)])
        self.assertFalse(report["all_at_or_above_target"])
        self.assertEqual(report["available_min"], TARGET - 1)

    def test_successive_increases_are_distinct_from_net_change(self):
        rising = summarize([reading(swap=s) for s in (0, 2, 4)])
        self.assertEqual(rising["swap_change"], 4)
        self.assertTrue(rising["successive_swap_increases"])
        flat = summarize([reading(swap=s) for s in (0, 4, 4)])
        self.assertFalse(flat["successive_swap_increases"])

    def test_missing_or_impossible_samples(self):
        for samples in ([reading()] * 2, [reading(-1)] * 3, [reading(swap=11)] * 3):
            with self.assertRaises(ValueError):
                summarize(samples)
