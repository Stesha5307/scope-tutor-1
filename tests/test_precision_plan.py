"""Planning calculations using artificial probability tables and public counts."""

import math
import unittest
from itertools import product

from scripts.precision_plan import distribution, eligibility, plan, sampling, workload


class PrecisionPlanning(unittest.TestCase):
    def test_projection_counts_one_original_and_one_prompt_per_group(self):
        self.assertEqual(workload(5, 3, 2), dict(groups=5, replies=40, ratings=80))
        self.assertEqual(workload(1, 1, 2)["replies"], 4)
        for invalid in (0, True, -1, 1.5):
            with self.assertRaises(ValueError):
                workload(5, invalid, 2)

    def test_exclusions_are_disjoint_and_scoped(self):
        pilot = dict(sample_groups=5, correct_work=[1], ambiguous=[5])
        short = dict(first=6, last=8, ambiguous=[6])
        self.assertEqual(eligibility(pilot, short), (5, 8))
        for change in (dict(first=7), dict(ambiguous=[5]), dict(ambiguous=[7, 7]),
                       dict(ambiguous=[9])):
            with self.assertRaises(ValueError):
                eligibility(pilot, short | change)

    def test_same_outcome_across_seeds_preserves_uncertainty(self):
        baseline = sampling(distribution(.25, .05, .2, 1, shared=True), 12, 1)
        tied = sampling(distribution(.25, .05, .2, 3, shared=True), 12, 3)
        self.assertEqual(baseline, tied)
        self.assertEqual(tied["mean_pp"], 5)
        self.assertAlmostEqual(tied["sd_pp"], 100*math.sqrt((.2-.05**2)/12), places=5)

    def test_compare_small_exact_distribution_to_exhaustive_enumeration(self):
        # A fair B coin, then two independent fair C coins on each of two problems.
        mass = distribution(.5, 0, .5, 2, shared=False)
        expected = []
        for bits in product((0, 1), repeat=6):
            b1, x1, y1, b2, x2, y2 = bits
            expected.append(25*(x1+y1-2*b1+x2+y2-2*b2))
        expected.sort()
        answer = sampling(mass, 2, 2)
        self.assertEqual(answer["central95_pp"], [expected[1], expected[-2]])
        self.assertEqual(answer["nonpositive_pct"], 100*sum(x <= 0 for x in expected)/64)
        self.assertAlmostEqual(answer["sd_pp"], math.sqrt(sum(x*x for x in expected)/64), places=5)

    def test_one_seed_agrees_under_both_models_and_no_change_is_degenerate(self):
        a, b = [distribution(.25, .05, .2, 1, shared=shared) for shared in (True, False)]
        for k in a:
            self.assertAlmostEqual(a[k], b[k])
        no_change = sampling({0: 1.0}, 5, 3)
        self.assertEqual(no_change["central95_pp"], [0, 0])
        self.assertEqual(no_change["nonpositive_pct"], 100)

    def test_invalid_scenarios(self):
        for b, d, q in ((0, .05, .2), (.25, .3, .1), (.1, .05, .8), (.98, .1, .1)):
            with self.assertRaises(ValueError):
                distribution(b, d, q, 3, shared=False)
        for mass in ({}, {0: .9}, {0: 1.1, 1: -.1}, {4: 1}, {1: float("nan")}):
            with self.assertRaises(ValueError):
                sampling(mass, 10, 3)

    def test_committed_aggregate_inputs(self):
        result = plan()
        self.assertEqual((result["screened"], result["eligible"]), (54, 44))
        self.assertEqual([s["groups"] for s in result["scenarios"]], [125, 154])
        for s in result["scenarios"]:
            self.assertEqual(s["practice_resampling_one_seed"]["nonpositive_pct"], 100)
            for scenario in s["hypothetical"]:
                for method in ("same_across_seeds", "independent_given_B"):
                    self.assertEqual(scenario[method]["mean_pp"], 5)


if __name__ == "__main__":
    unittest.main()
