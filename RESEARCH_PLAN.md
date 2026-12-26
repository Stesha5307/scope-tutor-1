# Scope Tutor-1 research plan

For unseen problem groups, does adding a QLoRA adapter trained on
MathDial improve Qwen3-4B's next tutoring response beyond a carefully developed,
frozen prompt?

**Phase 3 in progress.** Short replies completed on fresh practice cases.
False approval of incorrect work and safety flags need independent review.
The [four-update trial](docs/ADAPTER_FINDINGS.md) used familiar practice
problems. The main comparison remains open. Freeze a dated local protocol
before testing.

## What the comparison identifies

| Arm | Underlying checkpoint | Prompt at inference | Purpose |
| --- | --- | --- | --- |
| A | Original, converted once to 4-bit | No specialized system message | Baseline |
| B | Same | Frozen tutor prompt | Strong prompting baseline |
| C | Same plus selected adapter | Identical to B | Increment from tuning under B |
| D | Same adapter as C | As in A | Prompt removal after tuning |

The primary contrast is C−B on the [success rate](evaluation/README.md).
B−A measures prompting alone. D−A estimates the effect of deploying the adapter
without the prompt. C−D measures prompt reliance after tuning. Train with the
frozen B prompt so the primary comparison uses the adapter in its training
context. D then incurs a change in context. It cannot establish how training
without the prompt would perform.

Use the original chat-capable `Qwen/Qwen3-4B` in all arms. Quantize once with
MLX affine 4-bit groups of 64. Keep the tokenizer, chat rendering, non-thinking
mode, sampling policy, visible work and stopping rules fixed. “Unseen” means
absent from our training and development problem groups. GSM8K problems may
have appeared in pretraining. MathDial uses simulated students. This study
can assess tutor responses, with no direct measurement of student learning.

The [offline Polya benchmark](docs/EXTERNAL_BENCHMARK.md) asks a separate
question about tutoring systems on invented problems. External system E
stays outside the A–D study, prompt selection and checkpoint selection.
Keep its results separate even if the systems see identical student text.

## Phases and exit criteria

### 1. Establish the local environment — complete

- Inventory the repository, CPU, GPU, memory, disk, interpreter and compatibility.
  Record publisher licenses and proposed source revisions.
- Create an isolated environment and reproduce it with the lockfile. Verify
  dependency consistency, offline tests and a synchronized GPU calculation.
- Load and generate from a disposable 4-bit Qwen3 fixture without fetching
  weights or data. Record evidence and limitations in [LOG.md](LOG.md).
  No inference with the actual 4B checkpoint is claimed.

### 2. Establish a defensible problem split — complete

The [construction record](docs/DATA.md) accounts for all 2,262 source rows.
Two independent builds matched and the [lock](configs/mathdial.lock.json)
records zero cross-split conflicts. Of 1,031 groups, 722 are for training,
78 for prompt development, 77 for checkpoint selection and 154 for testing.

The [published split](https://aclanthology.org/2023.findings-emnlp.372.pdf#page=7)
mixes seen and unseen problems. Use only the pinned upstream `train.jsonl`
and create our own holdout. Leave upstream `test.jsonl` unopened. This
sacrifices data and direct published-split comparability for a clear boundary.

1. First develop the parser and grouping tests on invented fixtures. Then
   fetch just the named file, verify revision, license and SHA-256, and store
   an immutable local copy. Avoid automatic dataset loaders that fetch all splits.
2. Before human content review, group by shared `qid` **or** canonical problem
   text. Normalize Unicode, whitespace and case, preserving numeric values,
   operators and units. Link connected components transitively. Before allocation,
   define and test a conservative rule for near duplicates, including templates
   with changed names or numbers. Quarantine ambiguous cases and log counts.
   Audit duplicate dialogue and prefix fingerprints too.
3. Sort canonical component IDs by a seeded stable hash, breaking ties by ID.
   Allocate approximately 70/15/15% of groups to train/validation/test with
   seed 314159. Fix rounding and sort order in code. Partition validation
   groups again into disjoint prompt-development and checkpoint-selection
   halves. Never split individual turns. Keep all transformations with the parent.
4. During construction, compute only automated disjointness and integrity checks.
   Write the test portion and its ID map under `data/splits/sealed/`. Retire the
   mixed raw source from the development workflow. Expose only training and
   the appropriate validation subset to each stage. Deny test paths by default.
   Keep a local access log. Never sample or profile the sealed content.

**Exit** — two independent builds from fixed bytes reproduce identical manifest
hashes during construction. Require zero shared IDs, canonical questions,
duplicate dialogue fingerprints or unresolved cross-split near duplicates.
Reconcile every source row to exactly one group or an exclusion. Record aggregate
counts and hashes without printing held-out examples. Test that a development
loader refuses to open sealed paths. Lock the manifests.

### 3. Validate the model, scoring protocol and prompt — in progress

Verified the real checkpoint and local conversion. Audited 30 practice cases
and generated replies for 24 eligible problems under all three conditions.
See [the pilot record](docs/PROMPT_PILOT.md). On 20 fresh eligible groups,
five conditions produced 100 complete [short replies](docs/SHORT_STUDY.md).
All six [candidate slots](configs/prompt_candidates.toml) have been used. Twenty-four prompt-development
groups remain unscreened. Preserve them until calibration and safety review
inform the remaining development plan. Human calibration is incomplete.
Record prior exposure to study results and leave missing ratings blank. The fifth
candidate asks students to identify the quantities, explain relationships
and combine them, one step at a time. A [scripted follow-up](docs/STEP_CHECK.md)
checks this behavior separately from the first-response primary analysis.

The [paired practice analysis](docs/PROMPT_COMPARISON.md) found that Hint
and Probe each passed six of the same 20 problems, with two passes in
common. On [invented arithmetic pairs](docs/ARITHMETIC_FINDINGS.md),
Probe avoided explicit approval of wrong work but disclosed the result in
seven of 12 such replies. It suggested a specific check without disclosure
three times. In all three it used the same wording for correct work except
for the submitted number.

In [12 paired reasoning problems](docs/REASONING_FINDINGS.md) with the
same wrong answer, Probe focused on both students' respective mistakes
in eight pairs. Only two pairs also met the stricter guidance criteria.
No prompt isolated the copied numerator in any fraction pair.
[Wording](docs/QUANTITY_FINDINGS.md) and [division](docs/DIVISION_FINDINGS.md)
checks preceded the sixth candidate, [Guide](prompts/guide.txt).
The [six-prompt comparison](docs/GUIDE_PLAN.md) uses scripted histories.
Retain all candidates. No prompt is eligible for a freeze yet.

Use [independent review](docs/REVIEW.md) on the short replies. Retain the
earlier long-reply packets separately. A two-sentence request limits the
estimand to short replies and could constrain the model's reasoning. Decide
whether to retain it before freezing B. Include matched correct submissions
as a separate diagnostic of indiscriminate correction. Track endorsement of
incorrect work even when a response also supplies a corrected number.
Keep the first-response primary endpoint restricted to diagnosable mistakes.

- After authorization for large weights, verify the source revision and file
  digests, convert once locally and retain the conversion command and checksums.
  Run the local-directory smoke test. Confirm the actual prompt tokens,
  reproducible seed handling, stop behavior, bounded output and memory.
- Define the input contract using only visible context. Audit at least 30
  development examples against source roles. Test for gold, annotation and
  future-turn leakage. Predefine scoring and exclusion rules on development.
- Calibrate raters and execute the [bounded prompt search](prompts/README.md)
  on prompt-development groups. Use no selection or test examples to author
  candidates. Save scores for every candidate, including failures.

**Exit** — zero annotation or future-turn leaks in automated checks and the
manual audit. A and B run on identical cases. Record the rater calibration
outcome, frozen prompt hash, template hash, snapshot and generation parameters.

### 4. Prove loss correctness and resource feasibility

The [initial checks](docs/TEACHER_TARGETS.md) ran while Phase 3 human
review was pending. All 9,997 training replies passed structural checks with
two provisional prompts. The synthetic loss and initial adapter checks passed.
No main study updates have run. Inspect early generic requests and names absent
from visible work before deciding which teacher targets to use. Recheck
eligibility after freezing B. Compare 512 and 1,024 tokens if resources
permit, since the shorter limit strongly favors early turns.
The [CPU batch check](training/README.md#batch-verification) verified
teacher selection and exclusions with the provisional Connect prompt.
No changes to the original teacher text or model were made.

The [training dialogue audit](docs/DIALOGUE_FINDINGS.md) examined 30 new
training groups. With the provisional Connect prompt, 1,024 tokens retained
all sampled relationship questions identified by each AI pass. At 512, only
four remained in each pass. Preserve original dialogues. Treat flags as
review cues. Before any filtering, specify a versioned policy, quantify
coverage of initial replies and later context, and repeat the mask audit.
Keep this content check separate from human calibration and prompt selection.

The [opening policy preview](docs/CURATION_FINDINGS.md) found that skipping
general requests and bare greetings would remove all first replies from
96 problem groups even with 1,024 tokens. Retain the original reference.
Keep the greeting edit experimental. With longer sequences, check how many
examples come from each problem and each dialogue depth before fixing
the sampling rule. Record the share of first replies under that rule.

The [weighting comparison](docs/BALANCE_FINDINGS.md) proposes equal weight
per training group, divided evenly over its eligible teacher replies.
With Connect at 1,024 tokens this gives 19.1% to first replies and 80.9%
to follow-ups. Keep uniform reply weights as the reference. No rule has
been adopted. Before using weights, test loss and gradient scaling on
synthetic inputs, including incomplete accumulation windows. Recompute
coverage with frozen B, decide the budget and record the rule before
adapter training. Keep all model selection independent of the holdout.

The [synthetic GPU verification](docs/WEIGHTED_LOSS.md) passed for both
weighting rules with 8, 9 and 14 replies. The [optimizer rehearsal](docs/TOY_UPDATES.md)
verified four AdamW steps and checkpoint reload on a disposable layer
with nearly equal accumulation windows. Default precision failed the
numerical tolerance. The same check passed with full float32 matrix
calculations. Record the precision setting and dtypes before a Qwen
pilot and keep comparable operations consistent between arms. Verify
the choice on the actual model. The synthetic run does not satisfy the
Phase 4 exit criterion. Memory readings were below the planned headroom.

The [resource pilot preview](docs/RESOURCE_PILOT.md) verified a deterministic
32-example workload, spanning 282–512 tokens with the provisional prompt.
The controller passed simulated stop tests. Live memory readings blocked
entry. A [small Qwen3 rehearsal](docs/QWEN_LOOP.md) connected the
driver to a two-layer random model. The injected stop and final reload
passed in one invocation. A repeat across fresh processes is outstanding.
The separate Probe trial has since verified the local 4B model loader.
The prompt freeze remains open. Use the [pilot protocol](docs/RESOURCE_PILOT_PLAN.md) and record
any revisions before starting. Do not use this deliberately length-ordered
workload for model selection or general throughput estimates.

For a separate [exploratory comparison](docs/EXPLORATORY_COMPARISON.md),
the [separate launcher](docs/ADAPTER_TRIAL.md) fitted one adapter on
32 training groups in four updates. On 24 previously examined practice
groups, [one blinded AI review](docs/ADAPTER_FINDINGS.md) counted six
passes with Probe alone and five with Probe and the adapter. Nineteen
replies were identical. These familiar problems cannot establish
generalization or inform checkpoint selection. The exploratory adapter
is excluded from the main study.

- Expand training examples under the [teacher-only contract](training/README.md).
  Compare token spans on synthetic edge cases and at least 30 real training
  examples, including repeated text, Unicode and multi-turn histories.
- Verify one-step shifted loss numerically, zero loss weight on every
  non-teacher position and positive teacher count for every accepted example.
  Require exact trainable parameter names and no changes to frozen tensors.
- Only then run the [limited pilot](docs/ENVIRONMENT.md#first-pilot-budget).
  Track coverage, finite losses, swap, pressure, throughput, peak allocation
  and wall time. Reload the saved adapter and check fixed-input logits.

**Exit** — all mask and leakage checks pass, four updates complete within the
memory limits, only adapters change and reload reproduces logits within a
declared numerical tolerance. Set and log the training budget and stop rules
from measured throughput. A failing pilot requires a documented revision.

### 5. Select adapters and freeze the evaluation

- Predeclare a bounded schedule and evaluate at most three saved checkpoints
  per training seed on the selection half of validation. Use the same schedule
  for each seed. Choose the highest validation success rate subject to the
  prespecified safety and disclosure limits. Break ties by lower disclosure
  then earlier completed update. Never pick the best seed.
- Estimate power or precision and rating workload using development outcomes.
  Freeze the primary endpoint, meaningful effect, guardrails, sample size,
  seeds, exclusion and retry rules, rubric, rater plan, anonymization, resource
  protocol and analysis script. Run the whole pipeline on validation first.

**Exit** — a dated local freeze record ties code and lockfile digests to the
split, prompt, conversion and selected adapter hashes for every seed. Validate
that B/C prompts match byte-for-byte and C/D use identical adapters per seed.
A dry run must produce a complete paired table and intervals. Confirm zero
post-seal test reads. If selection fails, keep the holdout closed.

### 6. Perform one held-out evaluation

Verify the freeze record before enabling test access. Execute the fixed suite
once, log access, blind and rate outputs, then unblind and run the frozen
analysis. Preserve failed generations and deviations. Do not use test outcomes
to change prompt, checkpoint, eligibility or scoring.

**Exit** — every eligible group has a recorded outcome or documented failure
for every planned condition. Report the primary paired estimate, 95% interval,
all component and safety outcomes, seed sensitivity, agreement, costs and
exclusions. Label exploratory analyses. If contamination occurs, invalidate
the affected confirmatory claim and document it.

### 7. Reproduce and write up

Recompute the tables from local immutable outputs in a fresh locked environment.
Check estimates, denominators and figures against the original analysis.
Document limits from pretraining exposure, simulated students, rater effects,
prompt budget and sample size. Include negative, null and harmful outcomes.

**Exit** — a second computation agrees to the declared precision, deviations
are accounted for and a local report includes source attribution and a
reproduction manifest. Publication and any integration are separate decisions.
