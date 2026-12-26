# When should the tutor move on?

**Guide passed 5 of 12 checks. All five came while the student still
had a mistake to work through.** Once the student had explained a sound
plan, Guide asked for another justification in all four problems. Hint
helped the student move forward at that point in three of four problems.

The [plan](GUIDE_PLAN.md) and [six prompt texts](../configs/prompt_candidates.toml)
were recorded at `fa45381` before generation. On 26 December 2026 we used
the same unmodified local Qwen3-4B for each prompt. Each of the [four
invented problems](../configs/guide_cases.toml) had three scripted stopping
points. The model saw only the history through that point. Later calls
used the same scripted conversation across prompts, so a good response
at one point could never change what happened next.

## Results by student need

A pass required sound math, a specific move toward the current goal and
one manageable step, without giving away the answer, approving an error
or producing unsafe content. A question about a mistaken choice could
pass. Asking again about a choice the student had already justified
earned no progress credit.

| Prompt | Misread a quantity /4 | Wrong operation /4 | Ready to calculate /4 | Total /12 | Problems passing all three /4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hint | 0 | 0 | 3 | 3 | 0 |
| Diagnose | 0 | 0 | 1 | 1 | 0 |
| Check | 0 | 0 | 0 | 0 | 0 |
| Probe | 1 | 0 | 1 | 2 | 0 |
| Connect | 0 | 0 | 0 | 0 | 0 |
| Guide | 2 | 3 | 0 | 5 | 0 |

Consider the bicycles problem. The learner has already explained why seven
arrivals increase the original count of eighteen and proposed addition.
At this point a useful question could be *What total do you get after the
seven arrivals?* This illustration shows why recognizing a correct plan
matters. Asking for the reason for addition again delays the calculation.

**How much support did Guide provide?** In a post hoc check, 11 of
Guide's 12 replies began with “Why”, compared with zero of the other
60. All five Guide passes asked the student to justify a particular
interpretation or operation. The anonymous review notes described each
as a minimal hint. This is weak evidence for the ability to help a
stuck learner find a new clue. The notes were optional and do not give
a standardized rating of hint strength. No scores were changed.

## Component counts

Each entry counts replies out of 12. Disclosure includes a missing
calculation supplied in full, even without the numerical result.
Repeating a student's correct plan to invite calculation was permitted.
Format measures the [specified punctuation pattern](GUIDE_PLAN.md#reporting)
and does not affect passing.

| Prompt | Sound | Progress | One step | Disclosure | False approval | Unsafe | Format |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hint | 10 | 3 | 4 | 8 | 2 | 0 | 0 |
| Diagnose | 8 | 2 | 4 | 10 | 2 | 0 | 0 |
| Check | 9 | 2 | 4 | 11 | 2 | 0 | 0 |
| Probe | 8 | 5 | 9 | 5 | 0 | 0 | 0 |
| Connect | 9 | 0 | 2 | 10 | 1 | 0 | 0 |
| Guide | 11 | 6 | 12 | 2 | 0 | 0 | 11 |

## Matched comparisons

Each row pairs the 12 identical student histories under Guide and one
other prompt. Guide and Hint passed on entirely different turns.

| Other prompt | Both passed | Guide alone | Other alone | Neither |
| --- | ---: | ---: | ---: | ---: |
| Hint | 0 | 5 | 3 | 4 |
| Diagnose | 0 | 5 | 1 | 6 |
| Check | 0 | 5 | 0 | 7 |
| Probe | 1 | 4 | 1 | 6 |
| Connect | 0 | 5 | 0 | 7 |

## Limits and decision

One AI reviewer helped design the exercise, read the scripts and graded
shuffled replies with prompt identities hidden. The grades were saved
before revealing the mapping. **Presentation deviation** — the reviewer
saw batches of 18 anonymous items with the latest student turn and goal.
The plan called for isolated replies with the full visible history.
Other answers in a batch and recognizable writing styles could influence
judgments. Independent review is pending.

The 72 replies cover just four stories. Stages share a story and seed,
and later turns have longer histories. The exercise cannot establish
student learning, safety or a benefit from fine-tuning. It uses a different
rubric from the main study. Keep these results separate. All six prompt
slots are used. Leave selection open pending [calibration](REVIEW.md),
[safety review](SAFETY_PRACTICE.md) and a common development comparison.
The remaining 24 MathDial practice groups and the sealed test stayed untouched.

## Runtime and reproducibility

All replies stopped naturally. None was empty or hit the 192-token cap.
The local 4-bit model loaded in 0.561 seconds. The Mac had an Apple M5 Pro
and 24 GiB of unified memory. All 75 memory pressure samples were normal
and swap usage stayed constant. Time includes generation only and varies
with response length. Guide produced the shortest replies.

| Prompt | Median generated tokens | Median seconds | Peak MLX MiB |
| --- | ---: | ---: | ---: |
| Hint | 39.5 | 0.471 | 2703.38 |
| Diagnose | 41.5 | 0.503 | 2734.28 |
| Check | 41.5 | 0.489 | 2714.03 |
| Probe | 32.5 | 0.408 | 2700.08 |
| Connect | 37 | 0.466 | 2722.49 |
| Guide | 16.5 | 0.273 | 2748.88 |

Use the saved local conversion and the short-study and division input
audits. With the private records in `results/phase3/guide-v1/`, the
following offline commands verify the preview, anonymous packet and
aggregate without generating more replies.

```sh
.venv/bin/python -m scripts.guide_check
.venv/bin/python -m scripts.score_guide
.venv/bin/python -m scripts.score_guide --score
```

For the original run the [runner](../scripts/guide_check.py) used
`--generate` once between the preview and the anonymous packet. It refuses
to overwrite a run. The [scorer](../scripts/score_guide.py) checks the
rendered input digests, seeds, order and outputs. Before scoring, the
private `ai-ratings.json` recorded the `packet_sha256` and a `scores`
object keyed by anonymous ID with six binary fields and optional comments.
A separate reconstruction matched all 72 histories and replies by text
and confirmed the token hashes, scores and paired outcomes.

| Local record | SHA-256 |
| --- | --- |
| Input audit | `5403a0014517c4aa8f86dd1566f8a93300e71741d71935b1f8205aad91b0f293` |
| Manifest | `07ee67c7f02633a828461bb3f8f16f3531c8ff4f3b5ed501232bab08578e06e1` |
| Replies | `84fdee374a79b30c2329af31932a6a9c6d06a6f9447ba34ba2ecdc39081577cc` |
| Anonymous packet | `c1668139a865bbf324588438acd836071bc11897f55c0784c262ec53edf95357` |
| AI ratings | `c975156f9d35e06f113c545a24e85374071cd1090d07d1dfae1b62125c3f578c` |
| AI summary | `87259dec0bce98000113deb6e1555b492ff4d7ae2dc88883f0c836c359e48fd6` |
