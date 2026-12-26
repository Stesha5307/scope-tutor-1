# Training contract

**No training entry point is enabled.** The [draft pilot](../configs/study.toml)
is a future resource check. The [offline checks](../docs/TEACHER_TARGETS.md)
verified template boundaries, teacher-only loss and initial adapter wiring.
Prompt selection, a decision on training targets and the actual pilot remain open.
For the separate Probe experiment, see the [4B launcher](../docs/ADAPTER_TRIAL.md).
Its default command verifies inputs on CPU and has no update step.

## What receives loss

1. Assign whole problem groups to splits before producing examples. Parse
   MathDial roles and delimiters explicitly. Remove dialogue-act tags, reject
   malformed roles, and retain a local audit of excluded examples.
2. For each eligible teacher reply, construct one causal example ending at
   that reply. Use the problem, visible student work, earlier dialogue and
   frozen B system prompt. Map student to `user` and teacher to `assistant`.
   Drop later turns. Only include the initial incorrect solution if it is
   the student's visible submission, and include it once.
3. Render the prefix with the pinned Qwen template, generation header and
   `enable_thinking=False`. Check the exact token boundary against the response.
   Never infer a boundary by searching for a repeated substring. Reject or
   explicitly resolve template mismatches before training.
4. For token positions `[s,e)` occupied by **final teacher text**, score the
   logits at positions `[s-1,e-1)`. Exclude all system and student text, earlier
   teacher replies, headers, thinking delimiters, control tokens and padding.
   Content-only loss leaves end-of-turn prediction unsupervised. Track output
   truncation and stop behavior for all arms.
5. Reject empty, malformed and overlong examples before batching. Record
   exclusions by group and turn depth. Never truncate away supervised text.
   Normalize by the number of supervised tokens within each example, then
   average examples across the accumulation window. Document the resulting
   weighting of longer dialogues.

[MLX-LM prompt masking](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md#prompt-masking)
considers the last chat message the completion. A single complete conversation
would omit earlier teacher replies as targets. In version 0.32.2 the chat loader
derives a start offset, and the default loss uses an inclusive upper bound on
shifted positions. That can include template suffixes or the first padded token.
Use an explicit content span and a tested loss. Treat `mask_prompt=true` as
intent, insufficient on its own.

[examples.py](examples.py) verifies the pinned Qwen template and builds
right-padded batches with the [shifted mask](targets.py). Supply the two
arrays from `batch_arrays` in [loss.py](loss.py) to `teacher_loss`.
The second array contains a boolean for each next-token prediction. The
stock trainer's offset pairs are incompatible. Recheck the exact
training prompt and request once frozen. The [Metal test](../scripts/check_teacher_loss.py)
compares scalar loss and gradients, including zero gradient at masked logit
positions. Student tokens still supply information to later predictions.

## Batch verification

[The batch iterator](batches.py) consumes records in the caller's order.
Supply training records from `load_development("train")`, the tokenizer,
system prompt, common request, batch size, token limit and an audit callback.
Each teacher turn produces one audit event. Long turns are skipped whole.
The final batch may be smaller. Stopping early audits only the turns already
read. `Batch.collate()` returns CPU token and mask lists. `Batch.arrays()`
produces the MLX inputs. Keep the audit events separate from the model.

After the [initial target audit](../docs/TEACHER_TARGETS.md), run
`.venv/bin/python -m scripts.check_batches`. This CPU check uses Connect
and compares each training example with the earlier Hint length plus the
56-token difference between system prompts. It checks the order, omissions,
padding and exact decoded teacher text against the original turn.

| Token limit | CPU batch size | Retained | Excluded | Teacher tokens |
| --- | ---: | ---: | ---: | ---: |
| 512 | 1 | 3,102 | 6,895 | 52,198 |
| 1,024 | 3 | 8,985 | 1,012 | 179,548 |

Both covered 722 problem groups and all 1,561 first replies. The larger
batch exercises padding on CPU only. The proposed training microbatch
remains one. The [four-update 4B trial](../docs/ADAPTER_FINDINGS.md)
measured memory with Probe and a 512-token cap. The larger token limit and
the Connect workload still need separate measurements.

The [dialogue audit](../docs/DIALOGUE_FINDINGS.md) measures which kinds of
teacher invitations survive those limits. [Opening flags](opening_flags.py)
are used for analysis only. They have no effect on the batch iterator.
The [opening policy preview](../docs/CURATION_FINDINGS.md) pairs original
and edited histories in memory. It found that the loss of first replies
can be hidden by counting groups with any eligible reply. Keep the
preview separate from training.

## Example weights under consideration

The [balance audit](../docs/BALANCE_FINDINGS.md) compares five ways to
weight the same full pass without changing the batch iterator or MLX loss.
[balance.py](balance.py) returns exact weights in the order of the eligible
turns. Supply the complete eligible population at one limit. Recalculating
within a microbatch of one would give every example the same weight.
The proposed Group rule gives all replies for a problem group a combined
weight of `1 / number_of_groups`. The [synthetic check](../docs/WEIGHTED_LOSS.md)
verified the coefficients after shuffling and compared both the full loss
and accumulated gradients to independent calculations.

[weighted_loss.py](weighted_loss.py) implements the proposed calculation.
Compute `plan_windows` once over all eligible turns. For each scheduled
microbatch call `weighted_arrays` with the corresponding contributions.
The weighted callback returns a sum with scaling already applied. Sum
the gradients in each planned window without dividing again. Passing
that result into the stock trainer's fixed-count division would change
the scale. A [simulation](../docs/TOY_UPDATES.md) used this callback with
AdamW on a single disposable layer. The Qwen3-4B training path stays disabled.

For the simulation we pinned AdamW betas to 0.9 and 0.999, epsilon to
1e-8 and bias correction to false. The default matrix precision on this
Mac failed the first-step comparison. Full float32 matrix calculations
passed with the same bounds. Log the precision setting, dtypes and all
optimizer options explicitly before any real run.

## Resource pilot preparation

The [pilot plan](../docs/RESOURCE_PILOT_PLAN.md) and [preview](../docs/RESOURCE_PILOT.md)
describe the disabled four-update check. [pilot_workload.py](pilot_workload.py)
chooses a fixed length range from audited complete turns. The resource
trial uses 1/8 per reply. A single later reply can represent a group in
this sample. Do not pass this subset to the full-pass weighting function,
which expects the opening of every conversation.

[pilot_guard.py](pilot_guard.py) accepts a driver with four callbacks.
[qwen_driver.py](qwen_driver.py) implements these for MLX Qwen3. The
[fixture](../docs/QWEN_LOOP.md) supplies a fresh local random model and
simulated host readings. The 4B training launcher remains disabled.

- `load()` verifies identities and returns trainable tensor count,
  trainable parameter count and frozen tensor count.
- `accumulate(item)` checks the turn binding, computes the contribution
  and returns loss, target token count and whether gradients are finite.
- `update()` applies a single summed window and returns the completed
  index and finite checks for the parameters and optimizer moments.
- `verify()` returns whether frozen tensors match, whether the adapter
  changed and the maximum absolute logit difference after reload.

Synchronize each operation before returning. Supply the cumulative MLX
peak to a fresh guard. Do not reset the peak between readings. The caller
must persist the trace and progress counts even on failure, discard
pending gradients and release resources. The separate memory command
is read-only and its results cannot be reused for entry.

## Adaptation

Use MLX affine 4-bit weight quantization, group size 64. This is the MLX
QLoRA implementation, distinct from NF4 recipes. Freeze all original weights.
Apply rank-8 LoRA to query and value projections of the last eight blocks.
MLX-LM's `scale` multiplies the adapter output directly. Use 2.0, dropout 0
and AdamW with learning rate 0.00005 and zero weight decay for the pilot.
The expected trainable count is 655,360 from
`8 layers × rank 8 × ((2560 + 4096) + (2560 + 1024))`. Verify actual parameter
names and count before proceeding.

The [pilot budget](../docs/ENVIRONMENT.md#first-pilot-budget) counts eight
microsteps per optimizer update. Align saves to completed updates. In the installed
trainer validation runs before that iteration's update and saves run after it.
Score saved adapters by reloading them so the selected digest identifies
exactly what was evaluated.

**Keep test data physically separate.** MLX-LM 0.32.2
`mlx_lm/tuner/datasets.py::load_local_dataset` reads every present
`train.jsonl`, `valid.jsonl` and `test.jsonl`. Supply only the development
directory. Never supply a Hub dataset ID or a directory containing a holdout.
