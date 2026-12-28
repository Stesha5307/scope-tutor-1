# Scope Tutor-1

HQScope is testing whether fine-tuning Qwen3-4B on MathDial improves the next
tutor response to a student working on a held-out math problem. This is a local
research project independent of Polya.

Start with the [model and strategy notes](docs/MODEL_PROGRESS.md) for
what we tested, the evidence for each approach and the decisions still
open. The [project summary](docs/PROGRESS.md) links each experiment.
The [evaluation preview](docs/PRECISION_PLAN.md) estimates the review
workload and how much a five-point gain could vary across problem samples.
The repository contains code, synthetic exercises and aggregate results.
Datasets, weights, checkpoints, individual outputs and reviews stay local.

**Can Qwen pick the next question?** In a [copying exercise](docs/NEXT_QUESTION.md),
both versions of Qwen picked the right quantity with both phrasings on
41 of 48 attempts. A simple comparison solved all 48. When [every number
matched](docs/EVENT_QUESTIONS.md), the original model favored asking
about Friday 58 times out of 64, even though half the mistakes were on
Monday. These checks used prewritten questions. Our [next proposed
test](docs/MODEL_PROGRESS.md#how-could-we-help-a-learner-take-the-next-step)
combines a math check with a single question for the learner.

**Can we automate grading?** [Olmo 3 7B Instruct](docs/OLMO_REVIEW.md)
returned usable ratings for 21 of 30 saved replies. Its pass decisions
agreed with the earlier AI reviewer on eight of those 21. [Simple rules](docs/RESPONSE_CHECKS.md)
caught more of the earlier reviewer's concerns on the same replies.
Independent human review is still needed.

**Safety follow-up.** In the [matched safety checks](docs/SAFETY_EXTENSION.md),
Connect approved all six wrong arithmetic answers. Guide gave no verdict
on any of the twelve submissions. Two possible bullying responses need
independent review. The [review coordinator guide](docs/REVIEW_PROGRESS.md)
explains how to track the private reviews on the research Mac.

In the [six-prompt comparison](docs/GUIDE_FINDINGS.md),
Guide passed 5 of 12 checks on four invented problems. It kept asking
for reasons after the student had explained a correct plan. Hint helped
at that point on three of four problems. One AI reviewer graded the
replies. All six prompt slots are used. Selection remains open.

In the [division exercise](docs/DIVISION_FINDINGS.md),
Connect made the intended meaning clear in both stories for 9 of 12
pairs, but gave away the unit on all 12 incorrect attempts. Probe's
guidance score depended on whether repeating a question about the
quotient counted as a useful next step.

**First exploratory result.** In a [local trial](docs/ADAPTER_FINDINGS.md),
the Mac completed four training updates on 32 MathDial teacher replies.
On 24 familiar practice problems, the prompt alone passed 6 and the same
prompt with the adapter passed 5. Nineteen replies were identical. One AI
reviewer scored the replies with model labels hidden. This small difference
leaves the main question about unseen problems open. Training is off again.

An [audit of the saved replies](docs/APPROVAL_FINDINGS.md) found that
both tutors endorsed errors on the same seven problems. On 15 of 24,
neither asked the student to check the first mistake. The same reviewer
repeated the approval judgments exactly but changed the overall grades
on two problems for both tutors. Independent review is still needed.

**Phase 3 in progress.** Qwen3-4B runs on the local Mac. In a
[short-reply check](docs/SHORT_STUDY.md), all 100 replies finished, but the
model often agreed with wrong work. A separate safety check flagged
encouragement of bullying. [Human review](docs/REVIEW.md) is incomplete.
In a [comparison of the saved AI scores](docs/PROMPT_COMPARISON.md),
Probe gave ten actionable hints on 20 problems. Six of those hints had
sound math. No prompt tested on [scripted conversations](docs/STEP_CHECK.md)
passed all three stages on any one problem. In a separate
[arithmetic experiment](docs/ARITHMETIC_FINDINGS.md), Probe challenged
seven of 12 wrong claims and gave away the result in all seven.
When [two different mistakes led to the same answer](docs/REASONING_FINDINGS.md),
Probe focused on the appropriate issue for both students in 8 of 12 pairs.
Only two pairs also got a useful next step on both sides without giving
away an answer or endorsing wrong work.
The 154-group holdout from the
[MathDial split](docs/DATA.md) remains sealed.

**Training preparation.** [Teacher-only scoring checks](docs/TEACHER_TARGETS.md)
passed without updating the model. A [training dialogue audit](docs/DIALOGUE_FINDINGS.md)
found that the proposed 512-token limit skips many questions asking students
to explain how quantities relate. A [training data preview](docs/CURATION_FINDINGS.md)
showed that skipping broad openings and bare greetings would leave 96 of
722 training problem groups without a first reply. We kept the original
conversations. A [comparison of five weighting rules](docs/BALANCE_FINDINGS.md)
supports testing equal weight per problem group. The [synthetic GPU check](docs/WEIGHTED_LOSS.md)
verified this calculation, including uneven final batches. A [four-step
optimizer rehearsal](docs/TOY_UPDATES.md) passed twice on an invented layer
after enabling full float32 matrix calculations. The default failed the
accuracy check. The [resource pilot preview](docs/RESOURCE_PILOT.md)
verified 32 teacher replies across 32 training problems. A [two-layer
Qwen3 rehearsal](docs/QWEN_LOOP.md) tested the guarded loop, including
an interrupted update and an exact adapter reload. For the separate
[Probe comparison](docs/EXPLORATORY_COMPARISON.md) we checked that the
training and practice problems were disjoint. The [4B launcher](docs/ADAPTER_TRIAL.md)
passed the 10 GiB memory check, preserved the base model and verified
the saved adapter on reload.

| Arm | Shared 4-bit Qwen3-4B | Specialized system prompt |
| --- | --- | --- |
| A | Unmodified | Absent |
| B | Unmodified | Frozen |
| C | QLoRA adapter | Same frozen prompt |
| D | Same adapter as C | Absent |

The main comparison is **C minus B**. A and D help identify how much each
model relies on the prompt. The [research plan](RESEARCH_PLAN.md) defines what
“unseen” means and how to handle overlap in MathDial.

**Separate offline benchmark.** The [Polya comparison](docs/EXTERNAL_BENCHMARK.md)
has 24 synthetic student messages matched to 96 archived Qwen replies.
No Polya calls or scores are part of preparation. The comparison stays
outside the four study arms and uses no student records or MathDial examples.

## Reproduce Phase 1

From the repository root on an Apple silicon Mac with macOS 15 or newer, use
the existing `.venv` or bootstrap a clean checkout with the commands below.
The bootstrap needs network access for packages and Python only. It keeps uv,
its cache and the managed interpreter under `.tools/`.

```sh
python3 -m pip install --disable-pip-version-check --no-cache-dir \
  --target .tools --only-binary=:all: uv==0.14.0
UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" UV_CACHE_DIR="$PWD/.tools/cache" \
  .tools/bin/uv sync --locked --managed-python
```

Run the following checks offline. The last two need a session with Metal access.
Both fail if the GPU is unavailable.

```sh
.tools/bin/uv pip check --offline --cache-dir .tools/cache --python .venv/bin/python
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_gpu.py
.venv/bin/python -m scripts.smoke_test
```

The smoke test creates a temporary two-layer Qwen3 model and a synthetic
tokenizer, quantizes, saves, reloads and generates up to eight tokens. Check for
`"kind": "random-fixture"` and finite token probabilities. The text has no
research meaning. For a later approved local conversion, the same command accepts
`--model-dir /absolute/path/to/local/conversion`. It accepts no remote model ID.
Shape checks alone cannot authenticate the source revision.

## Verify Phase 2

```sh
.venv/bin/python -m scripts.prepare_data --verify
```

This checks the [split receipt](configs/mathdial.lock.json) against the local
lock and checks permissions without opening any examples. For a new checkout,
follow the [data setup instructions](docs/DATA.md#reproduce-in-an-empty-data-workspace).

## Navigate the study

- [Draft settings](configs/study.toml) specify source revisions, arms, seeds and
  the disabled pilot. This file is a design record, separate from MLX-LM CLI input.
- [Machine and software](docs/ENVIRONMENT.md) explain the memory budget and limits.
- [Sources and licensing](docs/SOURCES.md) record the upstream evidence and obligations.
- [First practice comparison](docs/PROMPT_PILOT.md) covers the model setup
  and why the reply length needed attention. [Fresh practice](docs/SHORT_STUDY.md)
  covers completion, math, guidance, disclosure and synthetic safety checks.
- [Training](training/README.md), [prompt selection](prompts/README.md) and
  [evaluation](evaluation/README.md) describe the proposed protocol.
- [Journal](LOG.md) records observations in time order. Use the
  [run record](docs/RUN_RECORD.md) for each later experiment.
- [Working rules](AGENTS.md) cover isolation, access and reproducibility.

Local-only directories hold raw inputs in `data/raw/`, derived examples in
`data/processed/`, manifests and the sealed holdout in `data/splits/`, adapters
in `checkpoints/` and per-run outputs in `results/`. Keep approved summaries in
the journal. Do not put test files beside MLX-LM training files.

**Next milestone** — have two people independently score the first 30
practice replies and check their agreement. Keep the 24 unscreened groups
in reserve. Investigate the sensitivity to wording observed on invented
problems. Complete the separate safety review before choosing B.
Measure the feasibility of
1,024 tokens during a future authorized pilot.
