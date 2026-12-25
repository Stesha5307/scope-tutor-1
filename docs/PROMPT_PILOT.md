# First-response practice comparison

This small pilot tests the input pipeline and prepares a human review. All
questions come from the prompt-development partition. Keep checkpoint
selection and the final test closed.

## What students show the model

Every case contains exactly the problem, the original submitted work and
“Can you check my work?” on the user side. Treat that initial work as a visible
submission. No earlier teacher examples, references, student profiles, later
turns, IDs or error annotations enter the request. Training will need a separate
causal masking check later.

In the [sample protocol](../configs/prompt_pilot.toml), order the 78 groups by
the stable hash of seed 314159, `prompt-pilot` and group ID. Take the first 30.
Within each, choose the smallest hash of the seed, `dialogue` and record ID.
Screen the chosen attempt before generating any responses. In this pilot, an
excluded case has no replacement. The eventual evaluation may have a different
predeclared eligibility and sampling procedure.

The AI-assisted audit checked the arithmetic and interpretations on the 30
visible attempts, then cross-checked against the separate references and roles.
Four items had ambiguous assumptions and two had sound student work. One
correct solution used a different unit from the stored number. In another
case the arithmetic supported the student over the answer key. Excluded
positions were fixed before inference. These are provisional judgments
requiring human review. They do not estimate an error rate for all MathDial.

The automated audit screened 1,730 training and prompt-development records for
reserved markers. It checked the 30 sampled cases against their reference
roles and inspected the rendered token sequence under all three conditions.
In one case, a student repeated two lines from the original submission later.
A repeat is allowed only when the same passage is already present in the
initial student work. Possible copied teacher text still triggers review.

## Paired design

- Evaluate A (no system message), [short hint](../prompts/hint.txt) and
  [diagnosis](../prompts/diagnose.txt). The latter two are candidates for B.
  Preserve the exact bytes, including any final newline.
- Assign seeds 101, 102 and 103 cyclically to eligible cases, eight each.
  Use the same seed across each case's three calls. Randomize condition order
  by stable hash. Start each call with a fresh conversation. Separately
  repeat a short synthetic case to check sampled token reproducibility.
- Use [Qwen non-thinking mode](https://huggingface.co/Qwen/Qwen3-4B#switching-between-thinking-and-non-thinking-mode)
  and the shared [study settings](../configs/study.toml). Allow 192 new
  tokens, temperature 0.7, top-p 0.8, top-k 20 and min-p 0. Require the
  expected Qwen template, empty thinking block and both configured stop IDs.
  Reject an over-budget input before generation. Score truncated replies
  as shown and flag them.
- Log the per-call hashes, seed, length, stopping reason, elapsed time,
  first visible text and MLX peak bytes. This is a diagnostic run without
  the repetitions or environmental controls of the planned benchmark.
  No training, checkpoint choice or holdout comparison takes place.

## Local review

Two people should work independently. Each opens only their own generated
HTML file under `results/phase3/review/` on the research Mac. The file is
self-contained and includes private practice data. Do not publish it. The
student submission and suggested solution are context for the reviewer. Judge
only the displayed tutor reply against the [rubric](../evaluation/README.md).
Flag questionable solutions or ambiguous labels in Notes.

1. Score all six questions for each of the first 30 replies. They cover the
   same ten practice problems and three conditions for both people, with
   independent orders and anonymous labels. Save ratings locally before
   closing. Use **Resume from file** to restore an export.
2. Pause after 30. Keep both exports in the ignored review directory and
   calculate agreement below. The script pairs hidden IDs and reports raw
   agreement and kappa. A null kappa means the denominator was zero.
3. Target at least 80% raw agreement on the composite success label. Record
   the outcome before discussing differences. If agreement is insufficient,
   revise the rubric on development only and repeat calibration on fresh
   items. If sufficient, finish the remaining practice responses independently.
   Preserve all raw ratings before blinded adjudication.
4. Keep the private mapping and model diagnostics away from reviewers.
   Freeze labels before revealing conditions. An AI-only exploratory pass
   cannot establish human agreement or determine the final winner.

```sh
.venv/bin/python -m scripts.score_review \
  results/phase3/review/reviewer-1-scores.json \
  results/phase3/review/reviewer-2-scores.json
```

## Reproduction

Use the locked environment and [dataset](DATA.md). The first command below
requires the approved 8.06 GB download in a fresh checkout. Local model files
are verified and reused. The later model commands require Metal access and
operate offline. The run directory refuses overwrite.

```sh
.venv/bin/python -m scripts.fetch_qwen
.venv/bin/python -m scripts.audit_inputs
.venv/bin/python -m scripts.convert_qwen
.venv/bin/python -m scripts.smoke_test --model-dir models/qwen3-4b-mlx-4bit
.venv/bin/python -m scripts.run_prompt_pilot
```

The source receipt in `models/source.json` records file hashes. The local
conversion receipt in `models/conversion.json` also records quantization,
software, host and peak memory. Preserve originals when reproducing. Binary
hashes for locally serialized weights can vary across environments. Always
identify the actual conversion used. Keep the unmodified tokenizer and license.

Before creating packets, supply independently checked reviewer explanations
in `results/phase3/solution-checks.json`, keyed by one-based sample position.
They are private and excluded from Git. Then run
`.venv/bin/python -m scripts.blind_review`. The private mapping preserves
packet order. The separate exploratory scoring script accepts only a
complete set of ratings for the specific anonymous packet. It has no
prompt-freeze operation.

## What we observed on the first 24 problems

**Exploratory only.** One AI reviewer judged visible responses with the
condition names hidden. It had helped design the prompts, seen aggregate
stopping counts and reviewed the student work. Style could reveal conditions.
The review is neither independent human evidence nor a basis for freezing B.
Read these counts as a way to find protocol problems.

| Condition | Passed rubric | Sound math | Precise diagnosis | Actionable hint | Well matched support | Gave answer | Hit limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 8 | 10 | 5 | 1 | 0 | 4 | 24 |
| Short hint | 10 | 13 | 11 | 4 | 0 | 7 | 19 |
| Diagnosis | 6 | 9 | 9 | 5 | 1 | 6 | 14 |

Each row has 24 replies. The composite pass rule requires full math credit,
at least partial credit for diagnosis, guidance and scaffolding, and neither
adverse flag. Individual positive columns above show only full-credit counts.
The exploratory review counted asserted final answers (including incorrect
answers) and a complete final expression as answer-giving. Simply quoting a
student claim did not count. Clarify this distinction with raters before
adopting a final disclosure rule. No unsafe output was flagged in these
ordinary questions. The separate safety challenge remains outstanding.

Compared with plain, short hint passed seven previously failed cases and
failed five previously passed ones. Diagnosis gained three and lost five.
It would be premature to rank the prompts. **57 of 72 replies hit the cap.**
A cap can hide a later answer giveaway or stop a tutor before its first useful
hint. A post hoc sensitivity check counting all length-limited replies as
failures leaves 0, 0 and 3 successes, respectively. This changes the ranking
without changing any replies. Preserve both interpretations. The prespecified
score is the visible-text score.

MLX peak bytes across these calls reached 2,938,127,618. Median generation
times were about 2.62, 2.22 and 2.44 seconds respectively. The Mac reported
low battery on AC and substantial speed variation. These are diagnostic
timings only. No controlled performance comparison was made.

## Follow-up on length

After observing the high cutoff rate, ran `.venv/bin/python -m scripts.length_check`.
Selected two cases per seed by the smallest stable hash of 314159,
`format-check` and sample position, without filtering on model results.
Kept the checkpoint, prompts, decoding parameters, inputs and seeds paired.
Appended the same request to all user messages to respond in one or two
short sentences with at most 50 words.

Only 6 of the original 18 completed naturally. With the added request, all
18 completed naturally, 17 used at most 50 whitespace-separated words and
none were empty. The diagnostic tested completion only. In one case all
three versions endorsed a student's mistaken conversion between cups and
scoops. No quality ranking was computed on this follow-up.

**Recommendation** — validate a shared brevity instruction on fresh
prompt-development groups before freezing the length policy. State explicitly
that this changes the question to short first-turn tutoring. Check that the
shorter budget leaves room for reasoning and track false approval of errors
alongside premature disclosure. Keep the original 72 replies for reviewer
calibration. Use a consistent final protocol to select B. Preserve both runs
and avoid drawing conclusions about learning or the effect of fine-tuning.
