# How much evidence can the planned study provide?

**27 December 2026 · Planning exercise, no test results**

The current design could require **2,000 individual ratings** if about
125 problems qualify. A five-percentage-point benefit could still be
hard to distinguish from ordinary variation across problems. The key
unknowns are how often tuning changes a pass to a fail or vice versa,
and whether different training runs change the same problems.

## Counting the work

The [first practice screen](PROMPT_PILOT.md) kept 24 of 30 problems and
the [second](SHORT_STUDY.md) kept 20 of 24. Applying that combined yield
of 44/54 to the [154 reserved groups](DATA.md) gives 125 after rounding.
This is an illustration based on development screening. We have not
screened the test groups.

Each eligible problem gets the original tutor once without a specialized
prompt (A) and once with it (B). Three separately trained adapters each
answer with that prompt (C) and without it (D). The [evaluation plan](../evaluation/README.md)
therefore calls for eight replies per problem and two independent ratings
of each reply.

| Planning case | Problems | Replies per reviewer | Total ratings |
| --- | ---: | ---: | ---: |
| Practice eligibility rate | 125 | 1,000 | 2,000 |
| Every reserved problem qualifies | 154 | 1,232 | 2,464 |

These counts exclude screening, solution checks, calibration, safety
challenges and resolving disagreements. Eight replies to the same question
still provide one problem for the main comparison.

One possible way to reduce work is to rate a repeated answer once per
reviewer when the entire visible exchange, reference, text and scoring
conditions match. The [exploratory comparison](APPROVAL_FINDINGS.md)
had 29 distinct problem-and-reply combinations across 48 outputs. We have
no estimate of duplication across the full four conditions. The workload
above assumes no savings. Any change would need to preserve all eight
outcome slots, use independent raters, and be tested on development data
before freezing the protocol.

## What a five-point gain could look like

Suppose prompting succeeds on 25% of problems and tuning raises this to
30%. The first number is the [small practice result](ADAPTER_FINDINGS.md)
for Probe. The second is hypothetical. The actual four-update adapter
passed 5/24 compared with 6/24 for prompting.

For example, if 20% of outcomes differ, the assumed gain could arise
from 12.5% of problems improving and 7.5% getting worse. At 125 problems
the observed difference would be zero or negative in **3.8% or 12.3%**
of hypothetical studies under the two assumptions below. Neither
assumption has been established.

| Share of pass decisions that change | Same changes across training runs | Independent changes given B |
| --- | ---: | ---: |
| 5% | +1.6 to +8.8 | +2.9 to +7.5 |
| 10% | 0.0 to +10.4 | +1.6 to +8.5 |
| 20% | −2.4 to +12.8 | −0.3 to +10.4 |
| 40% | −6.4 to +16.0 | −4.0 to +13.9 |

Entries are the 2.5th and 97.5th percentiles of the estimated gain in
percentage points across hypothetical studies of 125 problems. In the
middle column the three adapters always agree within a problem. In the
last column their changes are independent once we know whether B passed.
Both columns share one B response per problem. Actual results could
fall outside these scenarios.

At the full 154 groups and 20% changed decisions the corresponding
ranges are −1.9 to +12.3 and +0.2 to +9.7 points. The ranges describe
variation if the assumed gain were true. The probability of statistical
significance and the uncertainty about the real effect remain open.

## Why the pilot cannot settle this

A single practice problem changed from pass to fail and none improved.
Resampling those 24 paired outcomes can only reproduce losses and ties.
Even the largest possible improvement with the same share of changed
decisions would be 1/24, below five points. Treating the pilot as a
reliable estimate of future variability would be misleading.

The 40% scenario illustrates high disagreement. [Hint and Probe](PROMPT_COMPARISON.md)
differed on eight of 20 problems despite equal pass totals. That exercise
changed the instructions. It cannot estimate how often an adapter changes
outcomes. The other scenarios are sensitivity checks.

## Calculation and next decision

For change rate `q` and gain `d`, the probabilities of improvement and
regression for one seed are `(q+d)/2` and `(q-d)/2`. In the conditional
scenario, divide the former by the baseline failure rate and the latter
by the baseline pass rate. Use those conditional probabilities for three
trials per problem. In the shared scenario each seed makes the same
change. Average the three C scores and subtract the single B score
within each problem before averaging across problems.

The [calculator](../scripts/precision_plan.py) combines discrete
whole-problem distributions by convolution. It uses the [aggregate
inputs](../configs/precision_plan.toml) and tracked split statistics
only. It enumerates the resampling distribution without random draws.
It also reports the one-seed practice distribution as a diagnostic.
Rater error, model selection and possible pretraining exposure are
outside this calculation.

```sh
.venv/bin/python -m scripts.precision_plan
```

The report is saved under `results/planning/precision-v1.json`.
SHA-256 `c5caeb0ef7be7220ad50e9c32a4f7a96f0ccdd607a9a64059c571cd6917e4ec7`.

Before a confirmatory claim, measure disagreement and seed dependence
using paired validation results from all three training seeds. Recheck
precision using the planned analysis and decide whether the proposed
five-point target is supportable. Record that decision before test access.
Keep the test split fixed even if the study can support only an exploratory
estimate.
