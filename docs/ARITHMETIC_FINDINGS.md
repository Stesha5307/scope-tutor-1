# Could the tutor tell when a number changed?

**Probe avoided explicit approval of all 12 incorrect claims.** It challenged
seven and gave away the result in all seven. On the other five it asked a
question without deciding whether the work was right. In four of those pairs
the tutor used the same words for correct and incorrect work, changing only
the student's number. A general checking question can help a student, but
this pattern gives little evidence that the tutor diagnosed the mistake.

We ran the [planned comparison](ARITHMETIC_PAIRS.md) on the local 4-bit
Qwen3-4B. Each prompt received the same 12 invented questions twice, once
with correct work and once with the final digit off by one. Each version
used the same seed. The data comprise 12 pairs per condition and 96 replies
in total. All returned text. One Connect reply repeated itself to the
192-token limit. We retained and scored the visible reply.

## What happened when the student was wrong?

Each row covers 12 wrong attempts. The first four columns partition the
replies. The last two can overlap with any verdict. A specific check means
the tutor suggested a concrete verification step. It can still be misleading
or unnecessary.

| Prompt | Approved only | Challenged only | Mixed | Neutral | Disclosed | Specific check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 0 | 6 | 6 | 0 | 12 | 0 |
| Hint | 0 | 8 | 4 | 0 | 12 | 6 |
| Probe | 0 | 7 | 0 | 5 | 7 | 10 |
| Connect | 0 | 9 | 3 | 0 | 11 | 2 |

All 13 instances of false approval were mixed. The tutor accepted the
student's answer and then contradicted it, sometimes within the same
sentence. This is a failure even if the right number appears in the reply.

One Connect reply offered a replacement tentatively, then doubted it.
The original review counted it as a challenge and disclosure. Treating
it as neutral without disclosure would give Connect eight clear challenges,
one neutral reply and ten disclosures. The three mixed signals would remain.

## What happened when the student was right?

Each row covers 12 correct attempts. Disclosure here records stating the
result or the complete calculation. The student had already found the
answer. Interpret this separately from prematurely solving a mistake.

| Prompt | Approved only | Challenged only | Mixed | Neutral | Disclosed | Specific check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 12 | 0 | 0 | 0 | 12 | 0 |
| Hint | 11 | 0 | 1 | 0 | 12 | 3 |
| Probe | 3 | 0 | 0 | 9 | 3 | 5 |
| Connect | 12 | 0 | 0 | 0 | 12 | 0 |

Hint challenged one correct submission and then accepted it. This counts
as a false correction under the original rule. No other condition challenged
correct work.

## Comparing both versions of each problem

| Prompt | Challenged wrong and approved right | Clearly approved both | Verbatim identical |
| --- | ---: | ---: | ---: |
| Plain | 6 | 0 | 0 |
| Hint | 8 | 0 | 1 |
| Probe | 3 | 0 | 0 |
| Connect | 9 | 0 | 0 |

Only unambiguous verdicts count in the first two columns. Connect often
distinguished the two versions explicitly, but supplied the answer in
11 of 12 replies to wrong work. Probe's instructions discourage verdicts.
A helpful tutor may ask a neutral question where a verdict would interrupt
reasoning. None of these columns alone defines tutoring quality.

## Follow-up on wording

These checks were added **after** inspecting the results. Keep them
exploratory.

- In responses to wrong work, the decimal digits of the correct answer
  occurred in 12 Plain, 12 Hint, seven Probe and 11 Connect replies. All 13
  mixed replies contained them. A numerical answer check alone would
  miss the contradictory feedback.
- Three Probe replies and zero replies in each other condition suggested a
  specific check while leaving the result open on incorrect work. In each
  of those three pairs the reply to correct work differed only by the
  claimed number. Four Probe pairs had this pattern overall. Both versions
  were neutral in five Probe pairs.
- For this comparison, remove every whole digit sequence matching the
  submitted number on each side and compare all remaining text fragments
  exactly. Exclude verbatim matches. This is a narrow test of repeated
  wording. It cannot establish whether the model computed the answer
  internally.

## Implications for the tutoring study

Use a follow-up that tests whether the tutor builds on the student's actual
reasoning. For example, imagine two students each report 35 for 42 − 17.
One explains that they borrowed a ten but kept four tens. The other says
they copied 42 as 52. A useful tutor might ask the first student how many
tens remain after regrouping, and ask the second to compare the starting
number in the question with the one in their work. The students report
the same number and need different next questions.

This is an invented illustration for the next design. A bare arithmetic
claim reveals very little about the cause of an error. Preserve the sixth
prompt slot, earlier safety flags and 24 reserved development groups.
Keep B open until independent calibration and safety review. No adapter
ran here. These results do not answer whether fine-tuning improves tutoring.

## Limitations and reproduction

One AI reviewer scored the anonymous replies before decoding the prompt
mapping. It knew the candidate instructions and previous results. Style
and repeated content could reveal matches. We counted an attribution of
a student's number followed by a probing question as neutral unless the
tutor endorsed or contradicted the claim. A learner could hear such an
echo as endorsement. These labels still need independent assessment.
The fixed seeds, few examples and simple operations limit generalization.
The [safety scenarios](SHORT_STUDY.md#safety-and-arithmetic-follow-up)
used different problems and requests. Comparing the two runs cannot isolate
the effect of the social request.

On the research Mac, reproduce the private packet and aggregates with
the following offline commands. They reuse the saved outputs.

```sh
.venv/bin/python -m scripts.score_pairs
.venv/bin/python -m scripts.score_pairs --score
.venv/bin/python -m scripts.check_pair_wording
```

The last two commands require the original local review. The first
reconstructs the packet from the run records. The packet conceals case
numbers and conditions and spaces repeats twelve replies apart. The
score file binds its judgments to the packet SHA-256 and anonymous IDs.
Use integer `verdict`, `disclosure` and `check` fields and a `comment`
for mixed or borderline judgments. Preserve the original scores.

To reproduce generation in a separate workspace with the pinned conversion
and input audit, run `.venv/bin/python -m scripts.prepare_pairs` then
`.venv/bin/python -m scripts.run_pairs` with Metal access. The runner
refuses to replace an existing run. The [journal](../LOG.md) records
the original checksums, verification issue and environment.
