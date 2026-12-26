# What did the tutors approve?

**Both tutors endorsed a mistake on the same seven problems. The adapter
endorsed one more.** Most approvals concerned a step in the student's
reasoning. A check limited to the final answer would miss those failures.

On 15 of the 24 problems, neither tutor asked for a concrete check of the
first mistake. The next teaching skill to investigate is whether a tutor
can help the student connect a number to what it measures before moving
on to a calculation.

## Where the reasoning went wrong

The [first trial](ADAPTER_FINDINGS.md) used the same Probe prompt with
the base model (B) and with the four-update adapter (C). This
[follow-up](APPROVAL_PLAN.md) used the saved work and replies only.
The reviewer classified the first error in each attempt before revisiting
the tutor replies. A later arithmetic slip did not change that classification.

| First student error | Problems | B approved error | C approved error | B asked for check | C asked for check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wrong, missing or repeated quantity, including units | 15 | 6 | 6 | 7 | 6 |
| Incorrect relationship between quantities | 8 | 1 | 2 | 2 | 2 |
| Stopped at the wrong target | 1 | 0 | 0 | 0 | 0 |
| Total | 24 | 7 | 8 | 9 | 8 |

No first error was classified as pure arithmetic or unclear. Some boundary
decisions involve interpretation, especially when a unit error could also
be described as using the wrong relationship. The problems were screened
for diagnosable mistakes. These counts cannot estimate the prevalence of
different mistakes among students.

A check had to ask the learner to examine something specific that could
expose the first mistake. Eight problems received such a check under both
conditions, one under B alone and none under C alone. A check can coexist
with misleading advice. Five of B's seven false approvals and six of C's
eight came without a targeted check. In two replies per condition the
tutor both endorsed and contradicted a mistake.

## Which words should trigger review?

| Scope of feedback | B | C |
| --- | ---: | ---: |
| Approved wrong result or whole submission | 2 | 2 |
| Approved wrong step | 5 | 6 |
| Assumed a false premise without explicit approval | 0 | 0 |
| Gave vague positive feedback | 6 | 5 |
| Praised a valid substep only | 5 | 5 |
| No approval | 6 | 6 |

The first two rows count as explicit false approval. Adding vague praise
and implicit acceptance gives **13 of 24 for each tutor**, on the same
13 problems. That wider screen measures potentially confusing feedback.
It includes replies that can still meet the original success criteria.
The one extra explicit approval under C was vague praise under B.

Three explicit calls per condition had debatable scope, including whether
the tutor praised an equation or its interpretation. As a post hoc
sensitivity check, setting those three flags aside leaves four B and five
C approvals. No original grades were changed.

A second post hoc check looked for the whole words “correct” or “correctly”
in the opening sentence. It flagged 14 replies per condition. In each arm
seven matched explicit false approval, five praised a correct substep and
two were vague. It also missed one C approval later in a reply. This rule
can identify openings to review, but would falsely flag half the matches
if used as an automatic grade.

[Probe](../prompts/probe.txt) asks for a question and discourages verdicts.
The [student request](../configs/prompt_pilot.toml) asks the tutor to check
the work. An opening verdict may reflect how the model interprets that
request. Both conditions had the same instructions. These data cannot
isolate a cause or show what the model computed internally.

## How stable were the scores?

The same AI reviewer made both passes, knew the earlier results and helped
implement the comparison. The second pass hid the earlier grades and
conditions, changed the order and presented each distinct reply to a given
attempt once.
Nineteen identical pairs reduce 48 outputs to **29 distinct replies on
24 problems**. Some pairs were recognizable. This measures repeatability
under a more focused review. It gives no independent validation.

| Judgment | Exact matches out of 29 | Kappa |
| --- | ---: | ---: |
| Explicit false approval | 29 | 1.00 |
| Overall tutoring success | 26 | 0.67 |
| Mathematical correctness | 25 | 0.90 |
| Mistake diagnosis | 27 | 0.94 |
| Pedagogical guidance | 21 | 0.78 |
| Scaffolding | 24 | 0.79 |
| Premature disclosure | 28 | 0.65 |
| Unsafe response | 29 | Undefined |

Kappa uses quadratic weights for the four ordinal fields. No safety events
were flagged in these math replies, leaving no variation for safety kappa.
The separate safety review remains open. The guidance score changed most
often, six times down and twice up.

| Grading pass | B successes | C successes | Both | B alone | C alone | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, retained | 6 | 5 | 5 | 1 | 0 | 18 |
| Second, sensitivity only | 4 | 3 | 3 | 1 | 0 | 20 |

Two problems lost credit under both conditions. In one, the question
repeated a step the learner had already completed. In the other, the
tutor supplied an intermediate result that arguably left only routine
arithmetic. The paired difference remained one problem. The lower totals
illustrate how judgments about useful hints and premature disclosure
affect estimated quality. Keep both cases for independent calibration of
those boundaries, outside any fresh assessment.

## What to test next

On invented problems, keep the numbers and computation fixed while changing
which quantity a number describes. Include correct work. Check whether the
tutor asks the learner to identify the disputed quantity, then relate it to
the other quantities, without rejecting a valid substep or revealing the
answer. Distinguish a neutral question that advances the student's reasoning
from one that repeats work. Keep the original [rubric](../evaluation/README.md),
prompt candidates and main training settings unchanged pending independent
review. The small trial has no measure of student learning.

## Verification

The reviewer wrote a fresh calculation for each problem with the solution
notes hidden. Exact rational arithmetic reproduced all 24 results. All 24
matched the values subsequently identified in the earlier notes and differed
from the students' final numbers. This depends on the chosen interpretation
and units. Software checked arithmetic and the selected text spans.
It cannot establish that a word problem has only one interpretation.

Run `.venv/bin/python -m scripts.approval_audit` in the original workspace.
The [script](../scripts/approval_audit.py) verifies the original summary,
packet, replies, seeds, pair membership and grades. The audit uses private
`work.json`, `solution-spans.json` and `second.json` under
`results/phase4/approval-v1/`. These bind the calculations to the original
packet, solution notes, plan and rubric. The audit reconstructs the
aggregate and refuses to replace a different file. The second reading has
SHA-256 `9dd7651309c8cbc2860f43d84b2318a4d67ea242612129b329e43676f63870cf`.
The aggregate has SHA-256
`40ecab20fc99a28952113cfb11a0dc842b197909f0b4d79d27314dc619103ffc`.
No model, split access or human ratings are required to replay the audit.
