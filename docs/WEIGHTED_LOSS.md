# Do the intended training weights survive batching?

**Yes, in a synthetic check at fixed scores.** The Mac's GPU reproduced
an independent calculation for equal weight per reply and equal weight
per problem group. Only the final teacher response received direct
supervision. No model weights, training data or human ratings were used
in the calculation. The proposed weighting rule remains provisional.

## Why the final example matters

Imagine nine replies with scores from one to nine. Their average is
five. Averaging the first eight and then giving the last reply equal
weight to that entire set produces 6.75. The error comes from averaging
unequal sets, even though each individual score was calculated correctly.

The installed MLX-LM 0.32.2 loop applies gradients at multiples of the
accumulation count. Stopping after nine single examples with a count of
eight would leave the ninth unapplied. We tested a [separate calculation](../training/weighted_loss.py)
that splits the pass into windows of five and four. Each reply keeps its
global weight after shuffling. We sum its contribution within its window,
then average the window sums for verification. The [plan](WEIGHTED_LOSS_PLAN.md)
defines the scaling and why the standard trainer cannot use it directly.

A full pass over 8,985 eligible replies would use 1,117 windows of eight
and seven windows of seven. For 3,102 replies it would use 386 windows
of eight and two of seven. These are calculations from the earlier
[coverage figures](BALANCE_FINDINGS.md). No such pass was run.

## GPU results

Two runs on 2026-12-25 used the pinned local tokenizer, provisional Connect
prompt and deterministic synthetic scores. Each run used three overlapping
sets of invented examples, two weighting rules and two orders. The table
counts prediction positions in one padded batch for each size. Repeated
runs, orders and rules do not count as additional data.

| Replies | Window sizes | Scored teacher tokens | Excluded positions with exactly zero gradient | Padding included in exclusions |
| ---: | --- | ---: | ---: | ---: |
| 8 | 8 | 56 | 1,984 | 338 |
| 9 | 5 + 4 | 57 | 2,238 | 420 |
| 14 | 7 + 7 | 92 | 3,604 | 704 |

The independent Python calculation located the teacher token spans from
the rendered examples. It used the known group sizes to check the weights.
The GPU calculation used the shifted masks and checked the identity of
each reply against its assigned coefficient. We remapped the token IDs
one-to-one into 148, 153 and 176 classes to keep the check small.

| Check | Largest absolute error across cases |
| --- | ---: |
| Full padded loss | 3.38 × 10⁻⁷ or less |
| Individual score gradients | 9.68 × 10⁻⁹ or less |
| Accumulated loss, per window and full pass | 7.08 × 10⁻⁷ or less |
| Accumulated gradient on a shared class bias | 2.99 × 10⁻⁸ or less |

All errors were below the planned 10⁻⁵ threshold. The two numerical
reports matched exactly. The zero-gradient check applies at excluded
prediction positions. Earlier teacher and student messages still inform
later predictions through the input context.

## Limits and next decisions

The test exercised the loss callback with fixed scores, a common additive
vector and no optimizer. The [new calculation](../training/weighted_loss.py)
is separate from the default loss. Using it for training would require a
custom loop with the same identity checks, window boundaries and scaling.
An optimizer such as AdamW can produce different updates for different
orders. The test says nothing about how well the model teaches.

MLX peaked at 44.92 MiB during this small check. The Mac reported 4.02 and
4.01 GiB available at the two starts. The separate [resource check](ENVIRONMENT.md#reading-memory-measurements)
also fell below the project's proposed 10 GiB target. Recheck resources
before a pilot. Prompt selection, the final training rule and authorization
for training remain open.

## Repeat locally

Use the pinned environment, the existing tokenizer and the earlier
short-practice input audit for template verification. The GPU command
needs Metal access. The last command needs access to macOS swap counters.

```sh
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m scripts.check_weighted_loss
.venv/bin/python -m scripts.check_headroom
```

The [GPU check](../scripts/check_weighted_loss.py) writes a timestamped
report to `results/phase4/weighted-loss/`. Compare `checks_digest` across
runs. Time and memory fields can vary. The [memory check](../scripts/check_headroom.py)
writes a separate record under `results/phase4/headroom/`. Both directories
are private and ignored by Git.
