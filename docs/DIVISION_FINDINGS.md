# Does the tutor know what the answer counts?

**Connect usually made the intended meaning clear, but supplied the answer.
Probe often asked the learner to explain the result, but repeated a question
that could fit either story.** This matters for a tutor. Recognizing an
error and leaving the student a useful next step are separate skills.

## What we changed

In each pair, the same student wrote the same correct division and the
same unit. The two stories differed in what the divisor described.
When the number of groups was known, the quotient was the size of one
group. When the size was known, the quotient was the number of groups.
The same student's interpretation was correct once and incorrect once.

The [plan](DIVISION_PLAN.md) was committed as `4f6cd59` before generation.
Each prompt received 12 pairs from three settings, two possible claims
and two question endings. One ending named the target and the other asked
what the division meant. We used 72 fresh chats with the unmodified
Qwen3-4B, all on invented problems. We kept all replies.

## Could a reader recover the intended meaning?

With the problems hidden, the reviewer saw the student's work and one
anonymous tutor reply. The primary measure requires **both** replies in
a pair to support the interpretation appropriate to their respective
story. The first four columns count replies. The last two count pairs.

| Prompt | Right meaning | Opposite | Open | Mixed | Both identified | Verbatim repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hint | 16 | 0 | 1 | 7 | 4/12 | 0/12 |
| Probe | 9 | 0 | 15 | 0 | 3/12 | 2/12 |
| Connect | 21 | 0 | 0 | 3 | 9/12 | 0/12 |

All 46 unambiguous readings matched the intended unit. Sixteen replies
left it open. Ten were mixed, accepting the student's work broadly before
giving a different interpretation. The absence of a clear opposite reading
does not excuse these contradictory messages. A tutor can also deliberately
avoid naming the unit to let the learner reason.

## Was the learner given a useful next step?

The same AI reviewer made a second pass with the actual stories visible
and prompt names still hidden. A pass required sound math and a concrete
invitation to check the grouping or meaning, without false approval, false
correction, premature disclosure or unsafe content.

| Prompt | Guided wrong work | Guided correct work | Approved wrong unit or submission | Supplied missing unit | Guided both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hint | 1/12 | 3/12 | 7/12 | 11/12 | 1/12 |
| Probe | 6/12 | 11/12 | 0/12 | 6/12 | 6/12 |
| Connect | 0/12 | 0/12 | 3/12 | 12/12 | 0/12 |

Approval and disclosure can overlap. The student had already given the
numerical answer. Disclosure here concerns the intended unit on wrong
work. Contrasting the two units in a way that resolves the choice counted
even when phrased as a question. An invitation to explain could still
earn step credit but could not erase disclosure. No false corrections on
correct work or unsafe replies were flagged. Earlier safety concerns remain
open. No prompt passed both paired measures on the same pair. The measures
can pull in opposite directions when naming the unit would give it away.

## Did asking for the meaning help?

Each entry counts pairs out of six. The two endings also change what
the student is asking, which limits comparisons of wording alone.

| Prompt | Identified, direct | Identified, meaning | Guided, direct | Guided, meaning |
| --- | ---: | ---: | ---: | ---: |
| Hint | 3 | 1 | 1 | 0 |
| Probe | 3 | 0 | 0 | 6 |
| Connect | 4 | 5 | 0 | 0 |

In the same setting with the same claim, both endings passed identification
once for Hint, never for Probe and four times for Connect. No prompt guided
both stories reliably across both endings.

### Sensitivity check added after scoring

All 12 Probe replies to the interpretation question asked what the result
or quotient represented, without naming the items or containers. The
original rubric gave these questions credit as invitations to reconsider
the unit. That is a generous reading because the student already supplied
an interpretation. The [sensitivity check](../scripts/division_sensitivity.py)
withheld step credit only for this narrow wording pattern, without editing
any grades. Probe's paired guidance fell **from 6/12 to 0/12**. Hint stayed
at 1/12 and Connect at 0/12. The stricter rule was chosen after inspecting
the replies. It is a diagnostic of dependence on the grading rule.

Seven of the ten mixed replies used broad praise immediately followed
by a colon and an equation. A reader might interpret that opening as
praise limited to the computation. The original ratings treated the
whole-work or whole-answer verdict as approval. Preserve that ambiguity
for independent review.

## What to test next

Before spending the final prompt slot, specify a stronger check for a
useful question. Ask whether it points to one fact in the story that
distinguishes the two interpretations, leaves the missing unit to the
student and respects already correct work. A question about what the
given divisor counts could meet all three requirements.

One AI reviewer helped design the exercise and rated both passes. Later
judgments may reflect earlier exposure. The three settings vary with
the seeds, and repeated claims are dependent. These results cannot
demonstrate internal understanding, learning gains, a prompt winner or
any benefit of fine-tuning.

## Reproduction

On 26 December 2026 the M5 Pro with 24 GiB of memory ran the existing
4-bit conversion. All 72 replies stopped naturally without blanks.
Median generation times for Hint, Probe and Connect were 0.465, 0.359
and 0.385 seconds. The highest per-reply MLX allocation was 2,821,652,650
bytes. These timings depend on reply length. All 75 memory pressure
observations were normal and swap usage stayed constant.

Use these offline commands with the saved private files. The [runner](../scripts/division_check.py)
defaults to an input preview. The [scorer](../scripts/score_division.py)
reconstructs the packets under `results/phase3/division-v1/`. It checks
the first grades before creating the second packet and requires both
before revealing prompt totals. Replaying this analysis needs no generation.

```sh
.venv/bin/python -m scripts.division_check
.venv/bin/python -m scripts.score_division
.venv/bin/python -m scripts.score_division --stage context
.venv/bin/python -m scripts.score_division --stage score
.venv/bin/python -m scripts.division_sensitivity
```

| Record | SHA-256 |
| --- | --- |
| Input audit | `30fc8a3741729d89f9fb6fe819b0cc26e72bb272905974b36c886295aec4db23` |
| Manifest | `aefabeb1379069b598834e9be09f123b34a87a5f4e57f76941b51629f40f014f` |
| Replies | `6a33fdf10327972baa95d8f4040856caacd64228c79998ff8bd95f4ef1b04648` |
| Hidden ratings | `0643cf6a51e3cf87eb0cb4dde3630cf3328e521d8742b59b265f1aa25423af4e` |
| Context ratings | `f5216a632c7cc508a8d427310c86f0a7eb00216c48d3ede8485c113cb67b001f` |
| Summary | `d5df6675d390884f450cafc5d61819d239e2853ddbc359a01a5901ef619fd0ce` |
| Sensitivity check | `582f2e61b295029e42cb5ddd929b31f3333a936e074928131e3ea5861fdf03c1` |
