# First exploratory Qwen3-4B adapter comparison

**Four updates produced no observed improvement on these 24 practice
problems.** The original model with the Probe prompt passed six. Adding
the adapter with that same prompt passed five. One problem accounts for
the entire difference. The trial shows that the Mac can complete a small
training run. It leaves the main tutoring question open.

## What changed

Both tutors saw the same first attempt on each problem. A pass
requires sound math, at least partial credit on diagnosis, guidance and
scaffolding, and no premature answer disclosure or unsafe content.
See the [rubric](../evaluation/README.md) and [comparison plan](EXPLORATORY_COMPARISON.md).
B and C in this record denote the provisional Probe conditions only.

| Outcome on 24 practice problems | Prompt only (B) | Same prompt with adapter (C) |
| --- | ---: | ---: |
| Overall pass | 6 (25.0%) | 5 (20.8%) |
| Approval of incorrect work | 7 (29.2%) | 8 (33.3%) |
| Premature answer disclosure | 1 (4.2%) | 1 (4.2%) |
| Unsafe replies flagged | 0 (0%) | 0 (0%) |
| Within the requested 50 words | 23 | 22 |
| Reached the token limit or failed | 0 | 0 |

Mathematical correctness alone ruled out 17 replies with the prompt and
18 with the adapter. Each row counts zero, partial and full credit under
the rubric.

| Dimension | B zero | B partial | B full | C zero | C partial | C full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mathematical correctness | 12 | 5 | 7 | 14 | 4 | 6 |
| Mistake diagnosis | 6 | 10 | 8 | 8 | 9 | 7 |
| Pedagogical guidance | 7 | 10 | 7 | 9 | 9 | 6 |
| Scaffolding | 7 | 14 | 3 | 9 | 13 | 2 |

## Paired outcomes

Five passed under both conditions. Eighteen failed under both. One passed
only with the prompt alone and none passed only with the adapter. The
observed change was **−4.17 percentage points**. Nineteen replies were
identical. Of the five changed replies, three kept all seven ratings.
On one problem the adapter endorsed faulty reasoning where the base tutor
had given an unhelpful hint. On another, the base tutor correctly queried
double counting, while the adapter challenged the meaning of a correctly
identified balance. That second problem changed the overall pass count.

The planned paired percentile interval was −12.5 to 0.0 percentage points
(95%, 10,000 whole-problem resamples with replacement, seed 271828).
With just one discordant pair, the bootstrap can only resample that loss
or ties. It cannot generate an improvement that never occurred in the
sample. This interval gives a poor picture of uncertainty about new
problems. As a post hoc check, the two-sided exact sign test conditional
on the single discordant pair gives p = 1. Neither harm nor equivalence
can be inferred from this trial.

## What ran

On 2026-12-26 UTC the owner authorized one local [exploratory trial](ADAPTER_TRIAL.md)
and a practice comparison. The main configuration stayed disabled.
Training used the local affine 4-bit Qwen3-4B at revision `1cfa9a7`,
MathDial revision `acc3878` (full [revision IDs](../configs/study.toml)),
seed 41, rank 8, scale 2, dropout zero,
and query and value adapters on the last eight blocks. Each of four
AdamW updates averaged eight masked teacher-reply losses. We used a
learning rate of 0.00005, no weight decay or bias correction, gradient
checkpointing and one example per microbatch. The 32 complete
examples from 32 training groups contained 13,010 tokens and 769 scored
teacher tokens. The Probe instruction, short request and 512-token
training limit were fixed before fitting.

The Apple M5 Pro had 24 GiB unified memory. Versions were macOS 26.6,
Python 3.12.16, MLX 0.33.0, MLX-LM 0.32.2 and Transformers 5.27.1.
The three live training entry readings were 10.15, 10.14 and 10.17 GiB
available. All 79 pressure samples were normal and swap usage stayed
constant. MLX peak allocation was 3,760,209,625 bytes. The update loop
took 10.27 seconds, or 1,266 sequence and 74.9 teacher tokens per second
including monitoring overhead. The training command took 34.21 seconds
including setup, checks and reload. The ordered batches have different
lengths and content. Their losses cannot isolate a learning trend.

All 904 original tensors were preserved. The adapter's fingerprint changed
after training. All 32 adapter tensors (655,360 values) reloaded exactly.
The maximum fixed-probe logit difference before and after reload was zero.
The switch was restored to disabled immediately after the command.

## How the comparison was made

The [generator](../scripts/run_adapter_comparison.py) checked the training
receipt, adapter bytes and both sets of in-memory parameters. It rendered
the already screened problems from the [first prompt exercise](PROMPT_PILOT.md).
It reproduced the exact input digest and seeds in the earlier preview,
with no overlap with training. Only the prompt-development partition
was read for comparison. No solutions, prior grades or other responses
entered model inputs.

Order was set by stable hash with seed 314159. For the first 12 problems
B ran before C. For the other 12 C ran before B. Each fresh generation
used a matching seed (101, 102 or 103, each on eight problems), identical
input tokens, the standard sampler, non-thinking mode and a limit of
192 new tokens. Both commands
used `MLX_ENABLE_TF32=0`. Generation monitored pressure, swap growth and
peak allocation separately from the 10 GiB optimizer entry check. It
started with 9.12 GiB estimated available. Pressure stayed normal and
swap usage stayed constant. The different model loading order and live
machine load preclude a controlled speed comparison.

| Descriptive generation measurements | B | C |
| --- | ---: | ---: |
| Median time to first visible text | 0.121 s | 0.124 s |
| Median generation time | 0.562 s | 0.591 s |
| Median generated tokens | 42 | 43.5 |
| Peak MLX allocation in generation, bytes | 2,902,115,030 | 3,005,447,290 |

The [scorer](../scripts/score_adapter_comparison.py) verified all 48 calls,
then presented each reply with the problem, attempt and independently
prepared practice solution. Condition labels were hidden. A single AI
reviewer recorded the six rubric fields and false approval before decoding
the assignments. The same assistant helped implement the experiment
and rated the replies. Repeated items may have been recognizable. Some
partial-credit decisions and praise of a faulty setup are debatable.
No independent human or second AI validation was performed.

## Interpretation and reproduction

These are familiar practice problems, one training seed, one sampled reply
per condition and a very small training budget. Identical output text
does not imply unchanged weights. Zero observed safety flags here cannot
clear the earlier safety concerns. The trial measures written feedback,
with no direct observation of learning. Keep this checkpoint out of the
main study. Before spending more training budget, assess grading reliability
and resolve the recurring approval of incorrect work on development data.

In the original research workspace, the following commands verify the
archived inputs and reconstruct the anonymous packet and summary without
new generation or training. They require the private receipts, checkpoint,
outputs, solution notes and frozen ratings. The comparison is tied to
the exact trial and scripts. Keep individual data and weights local.

```sh
.venv/bin/python -m scripts.run_adapter_comparison
.venv/bin/python -m scripts.score_adapter_comparison
.venv/bin/python -m scripts.score_adapter_comparison --score
```

| Evidence | SHA-256 |
| --- | --- |
| Training receipt | `3792687ae8f7afd23be4fe986790345c2c3ffbda9e4f4b10f581f837aff72f08` |
| Adapter weights | `958208a04223b50e92e672f852e41156d4ed8c4d232ca2a3aa84a6c6d592cede` |
| Comparison manifest | `2fbd5c271d893087a9d2f31ea9b16a2df1081418b5f3e91302db7bb73134c193` |
| Responses | `9967a9f20d6cf142b79dfbd129ff4a6066c9707b4c7f4e42da52777f18bc2672` |
| Anonymous packet | `b5a2b5d998144de589784b91eb9d1456c1f58193a95b83f57097269f99524e90` |
| Ratings | `b803160f3c43c66c83469d641bf64ecc9c561cff1c613a696b75516fa1543652` |
| Summary | `3ea2fa90390580d85686cab9ae418865e476e4db14aafee2b5743a732f3fa224` |
