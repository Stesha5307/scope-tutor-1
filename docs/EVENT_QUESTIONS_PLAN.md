# Can a tutor find the wrong operation when every number matches?

**27 December 2026 · Follow-up proposed after the [copying check](NEXT_QUESTION.md)
and before any event scores**

The earlier synthetic exercise allowed a shortcut. Simply comparing
numbers identified the miscopied value. This separate exercise uses
the same numbers throughout each topic. Only the verbs, the student's
operations and the order of the notes vary.

## Examples and scoring

A shelf starts with 36 books. Six books go back onto the shelf on
Monday and six go back on Friday. One learner adds six on Monday and
subtracts six on Friday. Another subtracts on Monday and adds on Friday.
Both get 36. The first learner needs a question about Friday. The second
needs a question about Monday. Change the story to removing six books
each day and the target day reverses.

Use [four topics](../scripts/event_questions.py) covering books, ducks,
deliveries and savings. Each has two stories with opposite changes,
two submissions and one incorrect operation per combination. Present
each student's notes with the Monday action first and again with that
same action last. Word each question two ways. Each pair of questions
differs only in the day. Both days always appear in both the story and
the notes. A strategy based only on the story, only on the notes or
only on the numeric sequence cannot exceed half the decisions.

Use the same original Qwen, prior adapter, Probe prompt, short request,
tokenizer, [direct score](NEXT_QUESTION_PLAN.md#read-only-scoring) and
tie rule. Check scores against full masked loss on the first batch per
model. Use no neutral adjustment, sampling or optimizer. There are 16
distinct story and work combinations, 32 contexts after reversing the
notes and 128 candidate scores per model. Use the earlier inference
memory limits. Require the same ordered inputs for both versions.

The primary count out of 16 requires the model to favor a question about
the mistaken event under both note orders and both question wordings.
Also report each order and wording separately, preferences for Monday,
switches after reversal or rewording, ties, matches on both wordings
per context, and correct decisions per topic. Preserve the results
regardless of the direction of the effect.

This is a deliberately narrow test with repeated language, equal-sized
changes and one mistaken operation. A small vocabulary of verbs could
solve it too. Neither open-ended tutoring nor learning is being assessed.
Keep every prompt, calibration requirement, safety review and study
partition unchanged.

## Local reproduction

The default checks the fixed cases and input lengths on the local
tokenizer. `--run` is for a fresh replica with verified weights and
adapter. `--report` checks the original input digests before scoring
the stored numbers. Keep the results directory private.

```sh
.venv/bin/python -m scripts.event_questions
.venv/bin/python -m scripts.event_questions --run
.venv/bin/python -m scripts.event_questions --report
```
