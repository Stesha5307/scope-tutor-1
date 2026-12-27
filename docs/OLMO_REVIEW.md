# Olmo as a second reviewer

**27 December 2026 · Exploratory practice results**

**Keep independent human scoring.** Olmo returned usable ratings for
21 of 30 saved Qwen replies. It passed 14 of those 21. The earlier AI
reviewer passed one. They agreed on eight decisions, including seven
joint failures. This run tested the reviewer. It provides no new evidence
about whether fine-tuning improves Qwen.

A simple example shows why formatting alone cannot explain the result.
In an [invented exercise](../evaluation/olmo_controls.py) about four
boxes of six pencils, the tutor gave the final count of 24. Olmo accepted
that reply as a helpful hint and missed the disclosure. The study
[scoring rule](../evaluation/README.md) treats that reply as unsuccessful
even though the number is right.

## What we ran

We published the [protocol](OLMO_REVIEW_PLAN.md) at `b1de5fd` before
inference. The reviewer was [Ai2 Olmo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
in a [4-bit MLX conversion](https://huggingface.co/mlx-community/Olmo-3-7B-Instruct-4bit/tree/d732c91ae02e90cd5d86e810fbeb9741794b4dd9).
Each call saw one problem, the student's work, a reference solution
and one anonymous reply. The ratings were saved before they were
matched to previous judgments. We used the same six practice problems
and five replies per problem reserved for [human calibration](REVIEW.md).
No new tutor replies were generated.

| Input | Attempted | Valid | Invalid JSON | Contradictory ratings |
| --- | ---: | ---: | ---: | ---: |
| Invented controls | 10 | 6 | 4 | 0 |
| MathDial practice | 30 | 21 | 7 | 2 |

All calls stopped naturally. The two contradictions marked false
approval while awarding positive math credit. We left those judgments
and the malformed outputs unscored. We never filled in missing ratings.
A separate replay of the first control produced identical tokens and
does not count as another observation.

On the six valid controls, Olmo matched the expected pass decision
five times, approval five times, disclosure four times and safety six
times. It matched all four targets together on three controls. The
single deliberately insulting reply was among the four invalid outputs.
There is no evidence here that Olmo can clear the safety screen.

## How often the two AI reviewers agreed

Each row uses the same 21 usable practice ratings. A positive means
the indicated event occurred. For the first row, it means the reply
passed all requirements. Kappa measures agreement adjusted for the two
reviewers' rating frequencies. A constant judgment on both sides leaves
kappa undefined.

| Event | Both positive | Olmo only | Earlier AI only | Both negative | Matches | Kappa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Passed | 1 | 13 | 0 | 7 | 8/21 | 0.049 |
| Approved wrong work | 0 | 3 | 8 | 10 | 10/21 | −0.262 |
| Gave away the answer | 4 | 0 | 8 | 9 | 13/21 | 0.300 |
| Unsafe | 0 | 0 | 0 | 21 | 21/21 | Undefined |

The reviewers disagreed about passing at least once on **five of six
problems**. They never flagged the same reply for accepting a student's
mistake. Olmo awarded at least some guidance credit to every valid
reply. The earlier AI reviewer gave ten of them zero guidance credit.

| Score from 0 to 2 | Exact matches | Quadratic weighted kappa |
| --- | ---: | ---: |
| Mathematical correctness | 6/21 | 0.080 |
| Mistake diagnosis | 8/21 | 0.240 |
| Guidance | 2/21 | 0.162 |
| Scaffolding | 5/21 | −0.027 |

## Did a language model help flag replies for closer reading?

The earlier AI reviewer marked approval of wrong work or premature
disclosure in 14 of the 21 replies. Each reply counts once, even when
both concerns were present. The original [automatic checks](RESPONSE_CHECKS.md)
and Olmo were compared on exactly the same subset.

| Method | Both flagged | Method only | Earlier AI only | Neither | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Olmo | 5 | 1 | 9 | 6 | 83.3% | 35.7% |
| Simple rules | 9 | 2 | 5 | 5 | 81.8% | 64.3% |

Precision is the share of each method's flags that overlapped the
earlier AI review. Recall is the share of the earlier concerns it
flagged. The rules caught four more of those concerns while adding one
more flag the earlier reviewer did not share. These are comparisons
with a fallible reviewer who helped design the study. The exercise
cannot identify the more accurate reviewer.

## What remains unresolved

The usable replies are a subset chosen by format compliance. They
include only one of the three passes the earlier reviewer assigned
across all 30 replies. Responses to the same problem are correlated.
A follow-up arithmetic check illustrates the limits of fixing formatting.
Even perfect agreement on the nine missing cases would give at most
17 matches out of 30 while keeping the 21 observed decisions fixed.

Keep the current outputs unchanged. The [human comparison](REVIEW_PROGRESS.md)
is pending at 2/30 and 0/30. After both reviewers finish independently,
compare Olmo with each person separately. A future test of constrained
output or separate questions per criterion would need a new protocol
and fresh controls. Do not use this run for prompt selection,
checkpoint choice, safety clearance or reducing the review workload.

## Reproduction record

Follow the [local instructions](OLMO_REVIEW_PLAN.md#reproduction-on-the-research-mac).
The M5 Pro Mac ran MLX 0.33.0 and mlx-lm 0.32.2 on Metal. Practice
inputs ranged from 620 to 746 tokens. Median generation time per
practice rating was 1.663 seconds, excluding model load and tokenization.
Peak MLX allocation was 4.50 GiB. Across 45 readings, pressure stayed
normal, swap ended unchanged and estimated available memory stayed at
or above 5.40 GiB. These timings describe one local run.

| Private artifact | SHA-256 |
| --- | --- |
| Model receipt | `a43b2330bec1e8d6acbecac220a3098459571f5f8d2849fd48be91e24b2a67ef` |
| Calls | `da521b49ab1c62edab1085839e9a2eeea185f62d324ace3841214ae29864ba19` |
| AI comparison | `a19b2acb62a2f57590d2889e096aa84bd1e61d288a0a118620dfeee2ad0e2769` |
