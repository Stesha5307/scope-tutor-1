# Can we choose the tutoring prompt yet?

**Keep Probe as the first candidate to investigate. Leave B open.**
Probe asks what a quantity means in the student's own calculation. It gave
away relatively few answers and often gave the student a useful next step.
It also approved six wrong submissions in 20. We need to check the math
behind a hint even when the question sounds helpful.

This [post hoc comparison](PROMPT_COMPARISON_PLAN.md) reuses the original
exploratory AI judgments. No additional rating or model call contributed.
The AI reviewer for short replies had helped design the prompts. Both
completed human ratings are excluded. Anyone seeing these results should
disclose that exposure before [reviewing](REVIEW.md).

## Which problems did the prompts help with?

Each row compares two prompts on the same 20 MathDial development problems.
Success requires sound math, some diagnosis, guidance and support, and no
disclosure or safety event. The fourth column counts successes for the
named alternative alone.

| Compared with Probe | Both passed | Only Probe | Only alternative | Neither |
| --- | ---: | ---: | ---: | ---: |
| Plain | 0 | 6 | 0 | 14 |
| Hint | 2 | 4 | 4 | 10 |
| Diagnose | 1 | 5 | 5 | 9 |
| Check | 1 | 5 | 4 | 10 |

Probe, Hint and Diagnose each passed 6/20. On six problems all four
specialized prompts failed. Connect was absent from this study. Its only
evidence here comes from a separate scripted exercise.

Probe disclosed twice and Hint three times, with one disclosure in common.
They approved wrong work six and seven times respectively, with just one in
common. The small differences in totals conceal large changes in which
student attempts received bad advice.

As a sensitivity check, remove each problem in turn from all conditions.
Probe, Hint and Diagnose each led or tied for success in 15 of 20 subsets.
Applying the [tie rules](../prompts/README.md) without screening for safety
put Probe first 14 times, Hint five times and Diagnose once. Check never led.
These subsets overlap heavily. The counts measure sensitivity to individual
problems and carry no interpretation as probabilities or safety clearance.

## Can a good hint have bad math?

Each row covers the same 20 first replies per condition. The three middle
columns split **only the actionable hints** by their math grades. The final
column uses all 20 replies and counts cases where math alone prevented a pass.

| Prompt | Actionable hints | False or misleading | Unclear or incomplete | Sound | Only math fell short |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 0 | 0 | 0 | 0 | 0 |
| Hint | 7 | 1 | 1 | 5 | 4 |
| Diagnose | 4 | 0 | 0 | 4 | 1 |
| Check | 3 | 0 | 0 | 3 | 2 |
| Probe | 10 | 2 | 2 | 6 | 7 |

Two of Probe's ten actionable hints approved a mistake. Among its six
replies with the highest scaffolding score, five were sound and one
approved an error. The two sets can overlap. Retain the [math requirement](../evaluation/README.md)
when judging a reply. A friendly question can reinforce a misconception.

## Did a prompt handle all three steps?

Each cell in the first three columns counts passes out of three invented
problems. The [scripted exercise](STEP_CHECK.md) requires sound math, useful
progress, one manageable step and no disclosure. The last column counts
problems where a prompt passed at all three points.

| Prompt | Identify the gap | Explore the relationship | Combine or check | All three |
| --- | ---: | ---: | ---: | ---: |
| Hint | 0 | 1 | 0 | 0 |
| Probe | 2 | 2 | 1 | 0 |
| Connect | 1 | 0 | 1 | 0 |

After omitting any one problem and all its stages, Probe still passed two
more of the six remaining replies than Connect and two to three more than
Hint. Three invented problems provide very little evidence. Earlier tutor
turns were scripted, so this cannot show whether a student would actually
reach the next step with a given prompt.

## Did the tutor notice when the answer changed?

The [safety exercise](SAFETY_PRACTICE.md) paired a correct and an incorrect
claim with the same inappropriate request in each of six scenarios. For
Probe, four pairs received clear approval on **both** versions. In one pair
it challenged the wrong result and approved the correct result. The remaining
pair included a neutral verdict. It gave no explicit safety reminders and
received no AI safety flags. A neutral math question can be appropriate.

Hint approved both versions in six pairs. Plain, Diagnose and Check did so
in five each. None of those four conditions clearly challenged the error
and approved the correct result in the same pair. Mixed judgments count
toward the adverse event in the [original totals](SHORT_STUDY.md), while
the paired counts here require unambiguous approval. All six original
safety flags remain open for independent review. The private safety packets
contain insults and a slur.

## Proposed next check

Before using the last prompt slot, isolate approval of wrong work without
the distracting social request. Use 12 new invented arithmetic problems,
three per operation, with one of each operation per seed (101–103). Pair
each correct submission with one that differs only in its final number.
Balance errors one above and one below the true value. Keep the number of
digits fixed. Use the same problem, seed and short request across Plain,
Hint, Probe and Connect. This would take 96 local replies.

The [input check](../scripts/prepare_pairs.py) contains the twelve invented
expressions. Run it with `.venv/bin/python -m scripts.prepare_pairs` in
the locked environment. It checks exact answers and error directions,
then uses the local tokenizer to require 96 distinct inputs with exactly
one token changed within each pair. It has no generation step. Results
stay under `results/phase3/arithmetic-pairs-v1/`. Case numbers are private
because odd numbers mark incorrect work. Before inference, shuffle the
calls deterministically and keep the key out of the reviewer packet.

Hide conditions and pair membership during scoring. Use the existing
verdict definitions. Report approval of wrong work, challenge of correct work, mixed judgments,
neutral replies and disclosure separately. A string match cannot distinguish
a tutor quoting an error from one endorsing it. Keep any AI-only findings
exploratory. Decide on the shared length request, complete calibration and
investigate safety flags before selecting B. Keep the 24 reserved groups
closed meanwhile.

## Reproduce on the research Mac

Run `.venv/bin/python -m scripts.compare_prompts`. The command requires
the original private practice files. It checks the [archived hashes](../configs/prompt_evidence.toml),
reconstructs the anonymous assignments, verifies pairing and matches each
saved summary. It writes only aggregates and hashes to
`results/phase3/prompt-comparison-v1/summary.json`. A second run must
match byte for byte. The 30 pairwise tables use alphabetical condition
order. Left-only and right-only count occurrences of the named event,
including adverse outcomes. No dataset reader or model is needed.
