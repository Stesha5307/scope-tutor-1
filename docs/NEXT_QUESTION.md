# Same answer, different next question

**27 December 2026 · Synthetic exercise**

Qwen3-4B with Probe favored a question about the miscopied quantity
in **48 of 48** invented attempts with one wording and **41 of 48**
with a second. The four-update adapter made exactly the same direct
choices. Both versions passed **8 of 12** complete blocks, the main
[planned measure](NEXT_QUESTION_PLAN.md). A small program comparing
the quantities in order also solves all 48 cases, so this exercise
alone offers no reason to prefer a model to that program.

## What a good first question looks like

The garden in the problem has three rows of four plants. A student
writes six rows of four. Another writes three rows of eight. Both
report 24 plants. The first learner needs to revisit the row count.
The second needs to check how many plants belong in each row. If the
garden in the problem has six rows of eight, the right questions swap.

For each student the model scored two ready-made questions about
different quantities. The comparison used their conditional log
probabilities. No model generated new hints or graded a conversation.
A program computed which number disagreed with the problem. This
tests the ability to select a relevant question from a supplied pair.
It leaves open whether Qwen can write one or whether a student benefits.

## How stable were the choices?

Each block has two stories and two attempts. Each of the four combinations
uses two wordings. The strict count requires all eight choices to match.
There are four story types, each with three sets of numbers. The repeated
wordings and cells are dependent.

| Model and scoring | Wording 1 / 48 | Wording 2 / 48 | Right with both / 48 | Complete blocks / 12 |
| --- | ---: | ---: | ---: | ---: |
| Probe, direct | 48 | 41 | 41 | 8 |
| Probe with adapter, direct | 48 | 41 | 41 | 8 |
| Probe, adjusted | 46 | 46 | 44 | 8 |
| Probe with adapter, adjusted | 46 | 47 | 45 | 9 |

The secondary adjustment subtracts the preference between those same
two questions when the student gives no numbers. It changes the
wording and length of the student's work. On this measure the adapter
changed one choice. One extra case from a small set of related
templates provides little evidence of a training effect.

| Model and scoring | First quantity chosen, wordings 1 and 2 | Four cells correct, wordings 1 and 2 | Choice changed after rewording / 48 |
| --- | --- | --- | ---: |
| Probe, direct | 24, 19 | 12, 8 | 7 |
| Probe with adapter, direct | 24, 19 | 12, 8 | 7 |
| Probe, adjusted | 22, 22 | 10, 10 | 4 |
| Probe with adapter, adjusted | 22, 23 | 10, 11 | 3 |

No ties occurred. Six of the seven direct errors involved bought versus
sold books. The other involved rows and plants. Each entry below counts
blocks with all eight choices correct out of three.

| Model and scoring | Tickets | Books | Garden | Cards |
| --- | ---: | ---: | ---: | ---: |
| Probe, direct | 3 | 0 | 2 | 3 |
| Probe with adapter, direct | 3 | 0 | 2 | 3 |
| Probe, adjusted | 3 | 2 | 2 | 1 |
| Probe with adapter, adjusted | 3 | 3 | 2 | 1 |

## A useful shortcut and its limit

The [simple baseline](../evaluation/next_question.py) assumes a known
correspondence between two explicitly named quantities in a fixed order.
It finds the mismatch in every submission by construction. A strategy
using just the story or just the attempt gets at most half right.
These artificial cases cannot tell us how to align quantities in
unstructured student work. The [next challenge](EVENT_QUESTIONS_PLAN.md)
keeps all numerals fixed and changes the meaning of each event.

## Reproduction

The [plan and code](NEXT_QUESTION_PLAN.md#reproduction) were published
at `e9043c8` before scoring on the M5 Pro. Each version scored 288
continuations, including 24 neutral contexts with four questions apiece.
The same 4-bit conversion and [trial adapter](ADAPTER_FINDINGS.md) were
verified before use. MLX 0.33.0 and mlx-lm 0.32.2 ran with TF32 disabled.
Peak MLX allocation was 3.16 GiB. All 147 pressure readings were normal.
Scoring took 19.66 and 19.89 seconds respectively, excluding loading.
These are diagnostic timings. No training, MathDial content, prompt
selection or test access was required.

| Local evidence | SHA-256 |
| --- | --- |
| Preview | `eefdb930e0647769dfac65505ef86babe2d92e2013136b2d4cd706aa1ddb9313` |
| Scores | `dc65e91cd1c9cc5199b12b41bd5b08013cd2b3748ea628b5b0feda797cbbef62` |
| Report | `853c852081b4a9b2b1d7be9f40344124bf94f31921253c85b5a43e70b7c7dd57` |
