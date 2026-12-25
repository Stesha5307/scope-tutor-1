# What the training conversations teach

**Useful reasoning questions often come later.** In a fresh sample of 30
MathDial training conversations, the two AI readings found 16 and 19
teacher turns asking students to reason about relationships. Only four
of those turns fit the proposed 512-token limit in each reading. All of
them fit at 1,024 tokens with the provisional Connect prompt.

This is an exploratory audit of training content. No examples were changed,
no model was trained and no human ratings were filled in. The [coding plan](DIALOGUE_AUDIT.md)
was recorded before sampling. Two separate AI passes read the same 30
conversations in different orders. Each saw full transcripts with instructions
to judge the current turn using only preceding context. This cannot enforce
blindness to later turns. Neither pass saw length eligibility or the other's
labels while judging. The reviewers share a model family.

## What the student is asked to do

For an invented example, suppose a student multiplies a package count by
the price of a whole carton. “What does the price tag cover?” asks the
student to identify a unit. “Why would you use the number of cartons here?”
asks for a relationship. “How could you check your total against the
budget?” invites application. “Multiply 3 by 8” specifies the calculation
and leaves the reason unstated.

| Main invitation | Turns, Alpha | Turns, Beta | Dialogues, Alpha | Dialogues, Beta |
| --- | ---: | ---: | ---: | ---: |
| Identify a quantity, unit or goal | 19 | 21 | 12 | 14 |
| Explain a relationship or choose a strategy | 16 | 19 | 13 | 16 |
| Apply or check the result | 20 | 21 | 15 | 15 |
| Perform a specified calculation | 41 | 40 | 20 | 21 |
| Give a general explanation or retry | 32 | 30 | 26 | 26 |
| Other, including explanations without a task | 49 | 46 | 26 | 24 |

Each pass assigned one label per teacher turn. Dialogue counts overlap.
The two passes agreed on 170 of 177 turn labels and on whether 27 of 30
conversations contained a relationship question. They both identified 13
dialogues with such a question and 14 without. The remaining three depend
on how the invitation is interpreted. Agreement does not establish accuracy.

Only one dialogue in Alpha and three in Beta contained distinct invitations
to identify a quantity, explain a relationship and apply the idea in that
order. A student may already have completed one of those steps. Treat this
as a count of a specific teaching pattern, never a pass requirement. A single
teacher turn can do more than its assigned category captures.

## What fits with Connect

The lengths come from the [verified CPU batches](../training/README.md#batch-verification).
Each target includes all preceding visible history. Every limit covers all
30 sampled problems. Each pair below gives the Alpha and Beta counts.

| Limit | Teacher replies | Identify | Relate | Apply | Dialogues with the three moves in order |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 53 | 7 / 7 | 4 / 4 | 4 / 4 | 0 / 0 |
| 1,024 | 160 | 19 / 21 | 16 / 19 | 18 / 19 | 1 / 2 |
| Unrestricted | 177 | 19 / 21 | 16 / 19 | 20 / 21 | 1 / 3 |

**Recommendation.** Keep the small 512-token pilot for resource measurement.
If it fits safely, measure 1,024 before selecting the training length. The
additional space preserves examples of the desired reasoning. It also
increases the relative weight of later turns, while the study's primary
outcome concerns the first response. Measure that trade-off on development
data after the prompt and training policy are fixed.

## Openings and a possible intervention

Both readings identified 23 of 30 openings as generic requests for an
explanation or retry, 18 as using a name absent from visible inputs and 13
as both. Keep this fresh sample separate from the earlier [opening audit](TEACHER_TARGETS.md).
A general request can invite productive reflection. Neither flag on its own
proves that an example is poor teaching.

A separate [rule-based check](../training/opening_flags.py) looks for a
narrow set of greetings with a title-cased name absent from the problem
and work, and for entire requests like “walk me through your answer”.
The rules use no model or hidden profiles. They flagged 15 of the 18 name
cases and nine of the 23 generic openings in the fresh sample. Both AI
readings agreed with every positive flag there. Other wordings can be missed
and capitalized nouns can be mistaken for names. Across all 1,561 training
openings, 607 triggered the name rule, 445 the general rule and 157 both,
for 895 distinct flagged openings. A corpus-wide error count would require
verification of both flagged and unflagged examples.

### Post hoc sensitivity check

Simulate two exclusions on paper. One skips direct supervision on flagged
openings only, leaving them visible in later contexts. The other discards
the entire dialogue. Group and target counts cover the whole training
partition. Reasoning counts cover only the 30 sampled dialogues.

| Limit | Targets counted | Groups left | Replies left | Sample relationship turns, Alpha / Beta |
| --- | --- | ---: | ---: | ---: |
| 512 | All complete | 722 | 3,102 | 4 / 4 |
| 512 | Skip flagged openings | 640 | 2,207 | 4 / 4 |
| 512 | Skip flagged conversations | 458 | 1,511 | 2 / 2 |
| 1,024 | All complete | 722 | 8,985 | 16 / 19 |
| 1,024 | Skip flagged openings | 722 | 8,090 | 16 / 19 |
| 1,024 | Skip flagged conversations | 458 | 3,816 | 4 / 5 |

**Keep whole conversations for now.** Dropping flagged conversations removes
264 groups. Opening-only exclusion at 1,024 preserves all groups, but leaves
only 666 first replies as targets. It also leaves unsupported names visible
in later context. Before adopting that change, compare coverage of first
replies, inspect flagged and missed openings and predefine a name policy.
Any changed target policy needs its own version and repeated mask checks.
No evidence here establishes that a filter improves tutoring.

## Local reproduction

The original [training split](DATA.md), earlier opening sample, length
ledger and Connect batch report must be intact. Use only the training
reader. These commands use no GPU and protect existing results.

```sh
.venv/bin/python -m scripts.dialogue_sample
.venv/bin/python -m scripts.dialogue_report
.venv/bin/python -m scripts.opening_sensitivity
```

The first command creates two private packets under
`results/phase4/dialogue-audit/`. The second needs completed
`alpha-labels.json` and `beta-labels.json`. Each contains `reviewer` matching
its pass name, `packet_sha256` for the exact packet bytes and `labels` keyed
by anonymous dialogue ID. Each label contains a string `codes` with one
letter per teacher turn, a binary integer `name` and a short `note`.
The last command computes counts only. Label judgments can vary on repeat
readings. Reusing the saved labels reproduces the summaries exactly.
