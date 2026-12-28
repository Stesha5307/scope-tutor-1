# Which event should the student revisit?

**28 December 2026 · Exploratory follow-up**

**Qwen favored Friday even when Monday was the problem.** The mistake
was on Friday in exactly half of the comparisons. The original model
favored a question about Friday 58 times out of 64. With the small
adapter it favored Friday 56 times. This limits the case for relying on
a model to locate the first mistake from these scores alone.

## Why the previous result needed a harder check

In the [first exercise](NEXT_QUESTION.md) a simple comparison could find
the one miscopied number. Here the numbers always match. Suppose a shelf
starts with 36 books and gets six books back on each of two days. Both
students write 36 as their final count.

| Student's notes | What to ask about |
| --- | --- |
| Added six on Monday and subtracted six on Friday | Friday |
| Subtracted six on Monday and added six on Friday | Monday |

If six books were removed each day, both targets swap. No student,
answer or isolated day in the story determines the key by itself.
Each model scored two prewritten questions separately with the same
Probe prompt. Higher average log probability over the question's words
determined the preferred question. Each pair differed only in the day.

## Results

The [plan](EVENT_QUESTIONS_PLAN.md) specified four settings, two stories
per setting and two submissions per story. Each of the 16 combinations
was tested in two note orders and with two question wordings. The main
count requires all four decisions to be right for a combination. One
fixed choice of day would pass eight of sixteen.

| Check | Probe | Probe with four-update adapter |
| --- | ---: | ---: |
| Correct across both orders and wordings, out of 16 | 8 | 9 |
| Correct on both wordings in a given order, out of 32 | 17 | 18 |
| Choice changed when notes were reversed, out of 32 | 4 | 2 |
| Choice changed when the question was rephrased, out of 32 | 4 | 4 |
| Preferred Monday, out of 64 | 6 | 8 |
| Preferred Friday, out of 64 | 58 | 56 |
| Ties, out of 64 | 0 | 0 |

Both models passed all eight Friday cases across all four presentations.
For the eight Monday cases, Probe passed zero and Probe with the adapter
passed one. The adapter changed two individual preferences, affecting
one additional complete pass. The entire difference comes from the
second wording with the notes reversed.

| Correct choices out of 16 | Probe | Probe with adapter |
| --- | ---: | ---: |
| Monday first in notes, wording 1 | 10 | 10 |
| Monday first in notes, wording 2 | 10 | 10 |
| Friday first in notes, wording 1 | 9 | 9 |
| Friday first in notes, wording 2 | 9 | 11 |

| Correct choices out of 16 in each setting | Probe | Probe with adapter |
| --- | ---: | ---: |
| Library shelf | 8 | 8 |
| Ducks on a pond | 10 | 10 |
| Delivery van | 11 | 12 |
| Savings | 9 | 10 |

The 64 decisions reuse 16 submissions built from four templates.
They cannot support a general training benefit. The four-update
adapter stays outside the main study. No student learning, safety
or free-form response quality was scored here.

## What could explain the Friday preference?

A follow-up count found that the base model preferred Friday in 28 of 32
comparisons with Monday first in the notes and 30 of 32 with Friday first.
The adapter preferred Friday in 28 of 32 in each order. The *story* always
mentioned Friday second and later in time. The label, its position in the
story and chronology are confounded. The scores cannot distinguish those
explanations. A fresh control could swap names and narrative order
independently, include correct work and allow a choice to move on.

## Reproduction and memory

We published the [original plan and fixtures](EVENT_QUESTIONS_PLAN.md)
at `ffa157c` before inference. The Mac stopped two attempts under
sustained memory warnings. The first stopped after model loading. The
second stopped during adapter scoring. Neither produced a complete
score file and neither contributed scores to this report.

For the completed run we scored one candidate at a time and reduced
the MLX cache limit from 64 to 8 MiB. We retained the original tasks,
ordered token digest, checkpoints, scoring, first-batch cross-check,
memory limits and decision rule. The [runner](../scripts/event_questions.py)
checks both original input identities. The two earlier traces remain
under `event-questions-v1` and the complete run under `event-questions-v2`.

The M5 Pro ran MLX 0.33.0 and mlx-lm 0.32.2 with TF32 off. All 259
pressure samples were normal. Peak MLX allocation was 2.62 GiB.
The two passes took 12.24 and 12.12 seconds excluding load. No
training, sampling, model downloads or MathDial example access occurred.
Use the [local commands](EVENT_QUESTIONS_PLAN.md#local-reproduction) to
verify the saved comparison.

| Evidence | SHA-256 |
| --- | --- |
| First preview | `fbd2fca6be19e5f08ddcb9a6d5bf32c9224b24a3bde712e384e92452014ac0da` |
| Serial preview | `05ecaee60bf562e541e69d747ba1a46c625bb548238b0138b8818352622704de` |
| Scores | `6e564b6d7e8b05271c27c34692633160720d42fcd8a38b6c24cb57a287f4e509` |
| Report | `0f620eeab49327f5b476b44e0dd9f64276bbcdb190e5df5cc5e718425ce7dd83` |
