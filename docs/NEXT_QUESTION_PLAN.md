# Can Qwen pick the next question?

**Synthetic diagnostic · 27 December 2026 · Specified before model scoring**

In our [earlier exercise](REASONING_FINDINGS.md), Probe focused on the
appropriate error for both students in eight of twelve pairs. Only two
pairs also received helpful guidance under one AI review. The [two AI
reviewers](OLMO_REVIEW.md) subsequently disagreed often on other replies.
Test one narrower behavior with an answer we can verify mechanically.

## Keep the answer fixed and change which quantity needs attention

Consider two garden stories and two submissions. Each student has
copied one value incorrectly and then multiplied correctly. Both claim
24 plants. Here is the quantity that a targeted question should ask about.

| Story | Student uses 6 rows of 4 | Student uses 3 rows of 8 |
| --- | --- | --- |
| 3 rows of 4 | Rows | Plants per row |
| 6 rows of 8 | Plants per row | Rows |

The same submission needs a different hint when the problem changes.
The same problem needs a different hint when the submission changes.
A deterministic choice using only the story, only the work or only the
claimed result can get at most two cells right per block. A simple
comparison of the two ordered quantities is sufficient on these
templates. Include it as a deliberately narrow baseline. It assumes
the values are already aligned and one of them is wrong.

The [fixtures](../evaluation/next_question.py) contain three blocks
each of addition, subtraction, multiplication and division. The two
stories in each block have distinct correct answers. Both mixed inputs
give the same exact incorrect result, checked with integer or rational
arithmetic. Each of the 48 submissions has two possible next questions,
each targeting one of the two quantities. Repeat with a second wording.
The questions are written in advance. They include no numbers, answers
or approval. We score which quantity is targeted. Other valid ways
to help the student are outside this exercise.

## Read-only scoring

Use the verified local Qwen3-4B conversion with the unchanged
[Probe](../prompts/probe.txt) system text and the identical setup with
the [four-update adapter](ADAPTER_FINDINGS.md). Call these B and C
for this exercise only. Preserve the non-thinking template and short
user request. Render one story and one attempt per chat. In a separate
control for each story replace the work with the same statement that
the learner has written down the quantities and calculated an answer.

Each candidate is a separate assistant continuation. The other candidate,
case IDs, keys and theoretical answers are absent from the prefix.
Compute the average natural log probability of each candidate's content
tokens under causal prediction. Exclude the prompt, assistant header,
end marker and padding. Verify equal token counts within each pair and
the full shifted loss on the first and last batches per model. Use
float32 for normalization with MLX TF32 off. Use no sampling, optimizer,
generation seeds or parameter updates. Run B then C with the same order
and 72 contexts each, four alternatives per context. Monitor normal
inference pressure, swap and peak allocation with the project guard.
Require 5 GiB available at entry. Stop below 1 GiB or above 6 GiB MLX
peak at a scoring check.

## Measures

The **primary diagnostic** is the number of blocks out of twelve
in which direct scoring chooses the matching question for all four
cells under both wordings. A preference for the first role means its
score exceeds the second. Count an absolute difference at or below
0.00001 natural log units per token as a tie, without success credit.

Report correct choices, first-role choices and ties out of 48 per
wording. Count blocks with four correct per wording. Across both
wordings count changes of choice and cases correct twice. Also report
blocks with eight correct by family. The four cells and repeated
wordings within one block are dependent.

In a **secondary check**, subtract the corresponding score difference
on the neutral submission from the observed difference. Apply the same
decision and metrics. This asks whether the work shifted preference
toward the relevant hint. The control also changes the length and
content of the context. Report both methods regardless of outcome.
Do not use scores from other students to adjust any decision.

## Limits and precedents

[BLiMP](https://aclanthology.org/2020.tacl-1.25/) uses probability
comparisons on tightly controlled alternatives. [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html)
motivate checking systematic preferences with an uninformative input.
The subtraction here is our adaptation. [Vamvas and Sennrich](https://aclanthology.org/2021.blackboxnlp-1.5.pdf)
explain why comparisons of selected strings can tell a different story
from unconstrained generation. [MathTutorBench](https://aclanthology.org/2025.emnlp-main.11/)
likewise motivates evaluating different tutoring skills separately.

These are invented, explicit copying errors, with one structure per
operation and a limited set of questions. A model can succeed by
matching numbers. This cannot measure real learning, overall tutoring
quality, or success on unseen MathDial problems. Keep the six prompt
slots, human review, safety assessment, checkpoint selection and
sealed test unchanged. This exercise has no winner-selection rule.

## Reproduction

In the original workspace the [runner](../scripts/next_question.py)
checks local receipts. The default preview tokenizes the invented
inputs. Use `--run` for fresh offline scoring in a replica with the
verified adapter and conversion. Use `--report` to recompute the
summary from private scores without rerunning either model.

```sh
.venv/bin/python -m scripts.next_question
.venv/bin/python -m scripts.next_question --run
.venv/bin/python -m scripts.next_question --report
```
