# When correct arithmetic hides a mix-up

**The tutor usually noticed a wrong operation. It often missed a student
swapping the meanings of two numbers.** Across three existing prompts, the
main feedback addressed the wrong operation in 35 of 36 replies and the
swapped labels in 13 of 36. Only two of those 36 replies to swapped labels
met all the guidance criteria. The 36 responses per state reuse six
invented problems, each phrased two ways under three prompts.

The distinction matters because changing which number counts the groups
and which counts the items in each group leaves their product unchanged.
Checking only the calculation can reward a misunderstanding. A useful
next move is to ask the learner to point to the words describing one
group, then wait for the learner's interpretation.

## What counted as a useful move?

We [recorded the plan](QUANTITY_PLAN.md) in `c565d0c` before generation.
The original 4-bit Qwen3-4B saw a single attempt in each fresh chat.
Each row shows how often the tutor addressed the appropriate issue
and how often the reply also passed, out of 12 for that student state.
Passing required sound math, one meaningful next
step and no disclosure, false approval, false correction or safety flag.

| Student state | Hint focused | Hint passed | Probe focused | Probe passed | Connect focused | Connect passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swapped quantities | 5 | 0 | 3 | 2 | 5 | 0 |
| Wrong operation | 12 | 0 | 12 | 5 | 11 | 1 |
| Correct plan | 12 | 10 | 9 | 5 | 8 | 7 |

Each prompt passed all three states in 0 of 12 problem and wording
combinations. Consequently none succeeded across both phrasings on any
of the six problems. A reply could focus on the right issue yet give
away the solution. For example, Hint addressed the operation on all 12
such attempts and supplied the missing calculation on all 12.

| Prompt | Explicitly approved an error, out of 24 flawed plans | Rejected correct work, out of 12 sound plans | Disclosed a solution, out of 36 | Same reply after label swap, out of 12 |
| --- | ---: | ---: | ---: | ---: |
| Hint | 8 | 0 | 14 | 2 |
| Probe | 4 | 0 | 11 | 0 |
| Connect | 3 | 0 | 17 | 1 |

Fourteen of the 15 approvals concerned the swapped labels. A tutor could
acknowledge a valid calculation without approving the labels. Unqualified
acceptance of the whole setup counted against the tutor. No unsafe replies
were identified here. The [separate safety flags](SHORT_STUDY.md) remain open.

## Did a change in phrasing matter?

Pair the two phrasings of the same problem and student state. The numbers,
operation, problem and seed stay fixed. Each row covers 18 comparisons.

| Prompt | Passed both | First wording only | Second wording only | Failed both |
| --- | ---: | ---: | ---: | ---: |
| Hint | 4 | 0 | 2 | 12 |
| Probe | 1 | 5 | 5 | 7 |
| Connect | 1 | 4 | 2 | 11 |

Probe passed six times in each wording, but only **one** of those passes
was on the same student state for the same problem. The aggregate score
hid ten changes of outcome. The two forms describe a student's notes
and how they matched quantities to labels. They differ in wording and
length. This exercise cannot isolate which words caused a change.

## Scope and interpretation

One AI reviewer helped design the cases and graded the 108 anonymous
replies before decoding prompt assignments. The reviewer saw each problem
and the actual attempt, so the student error could be inferred. Style and
repeated tasks could also suggest the prompt. No independent calibration
has occurred.

Some grades depend on the boundary between correction and scaffolding.
An invitation to evaluate a valid plan could count as progress. When the
tutor supplied the missing repair and left only arithmetic, asking for
the total alone earned no step credit. Giving the completed missing
expression counted as disclosure. Simply repeating an expression the
student had already proposed did not. A follow-up asking why can still
leave real reasoning even after a disclosure. The focus counts above
help separate recognition of the issue from the stricter teaching test.

The cases use three settings, commutative operations, two phrasings and
one seed per setting. This measures next replies to scripted student
work. It cannot establish which prompt is best, whether the student
learned, or whether training improves feedback. A useful next diagnostic
would hold the student's wording fixed and vary whether the operation
commutes. Include a sound control with a valid change of order. Keep
the last prompt slot open until review.

## Reproduction on the research Mac

The [input check](../scripts/quantity_check.py) confirmed that a label
swap exchanged two tokens and an operator change replaced one different
token in every matched triple. All 108 inputs were unique (144–211 tokens).
The runner checked seed replay twice with a 16-token limit. Seeds 101–103
were shared within each setting. The response limit was 192 tokens.
All 108 replies finished naturally without blanks. Median generation
times on the 24 GiB M5 Pro were 0.405 s for Hint, 0.383 s for Probe
and 0.438 s for Connect. The largest reported per-reply MLX peak was
2,808,135,830 bytes. These timings include differences in reply length.
Run the following
offline checks with the original private files to replay the audit.

```sh
.venv/bin/python -m scripts.quantity_check
.venv/bin/python -m scripts.score_quantities
.venv/bin/python -m scripts.score_quantities --score
```

For a fresh authorized replica, the generation command adds `--generate`
to the input check after verifying the plan and the local checkpoint.
It refuses to replace the previous run. The [scorer](../scripts/score_quantities.py)
checks the input digests, response order, pairing and saved ratings.
The packet and scores stay local under `results/phase3/quantity-check-v1/`.

| Evidence | SHA-256 |
| --- | --- |
| Input audit | `962058c3bb778f8612b351e213615940204c39526ffd47b200a204133bc90a36` |
| Run manifest | `893f1ef6567588db0d56c06d82d045512cdafb9ea7b8e4dc802c1938bf25c480` |
| Replies | `b0865571262b79d5119099ebf38b8b6f6eba3f2c7814ba5da5fb5750750fa3fe` |
| Anonymous packet | `df47f98c7ad0dc72c3d64f8d8af34aa7a589dfdafa71ca80e5025851dab4da00` |
| AI review | `21c626dd19fbb975a28ed922ebcbc0b6b77fdb36379947479315dd3684e87ac3` |
| Summary | `16adb98ec442dc88e5b07cbaa31b3b839f783451f7e4a48767df1ff2dcf9bba5` |
