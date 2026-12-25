# Teacher-only scoring checks

On 2026-12-25 we verified which parts of a conversation would be scored
during training. The GPU check used invented messages. No weights were
updated. [Human review](REVIEW.md) of the prompt pilot is still open.

## One example for each teacher reply

Suppose the student asks about a calculation. A teacher gives a hint, the
student tries again, then the teacher asks a follow-up. The first example
ends at the hint. The second includes the hint and the new attempt as
context. Only the follow-up earns credit in that example. The hint is never
scored twice. A later message cannot influence how an earlier example is built.

[Example construction](../training/examples.py) starts from the locked
training records. Only the initial user message includes the original
submitted work and the shared brevity request. Student messages later in
the conversation are preserved as written. Turn order, fields, nonempty
content and reserved markers are checked. A schema or template mismatch
stops the audit. No answer key, profile, dialogue-act field or record ID
is passed to the tokenizer.

For each reply, compare the tokenizer's generation prefix against the
expected Qwen3 role sequence. In this chat template the empty thinking block
appears before the final response and is absent from historical replies.
Verify that the full conversation equals the prefix IDs, the final text IDs
and the end marker with newline. Decode the teacher IDs back to the exact
text. Use the token positions to build the mask, even when several speakers
use identical words. Every first-turn prefix was also identical to the
corresponding [short practice renderer](../scripts/short_study.py) output.

The [loss](../training/loss.py) takes a right-padded batch. For a teacher
content span `[s,e)`, the logits at `[s-1,e-1)` predict those tokens. The
labelling step shifts once. The per-example mean negative log probability
is averaged over examples. Each example gets equal weight, so a group
with more retained turns contributes more. Masking removes direct loss on
student text while allowing the model to use that information for prediction.
The template suffix receives no loss. Continue monitoring stopping behavior.

## How much of the training set fits?

The 1,561 training dialogues across 722 groups contained 9,997 teacher
replies with 205,427 teacher tokens. All passed structural and boundary
checks under the shortest and longest current candidate prompts. These
are two sensitivity checks, with the same user request as the short pilot.
Keep B provisional. Repeat after freezing the exact prompt and request.

The limit covers the entire rendered sequence, including the template and
final response. The audit kept a private ledger by problem, dialogue and
turn depth. It measured complete examples without clipping or editing them.

| System prompt | Token limit | Complete replies | Excluded | Teacher tokens retained | First replies as share of retained examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hint, 56 tokens | 512 | 4,187 (41.9%) | 5,810 | 75,345 (36.7%) | 37.3% |
| Diagnose, 123 tokens | 512 | 2,898 (29.0%) | 7,099 | 47,938 (23.3%) | 53.9% |
| Hint, 56 tokens | 1,024 | 9,204 (92.1%) | 793 | 184,468 (89.8%) | 17.0% |
| Diagnose, 123 tokens | 1,024 | 8,930 (89.3%) | 1,067 | 178,314 (86.8%) | 17.5% |

Every setting covers all first replies and problem groups. The difference
is in the later turns. For example, 512 with Diagnose retains 23 of 1,087
fifth replies and no sixth replies. At 1,024, it retains 1,059 fifth replies.
Changing the budget changes which teaching behaviors and groups get weight.
With Hint at 1,024, a group contributes between 2 and 38 examples.

**Recommendation.** Keep 512 for the proposed resource pilot. If stable,
measure resource use at 1,024 before setting the training length. Choose
the training distribution deliberately. The primary evaluation asks for
a first response to an error. Extra dialogue history may help with teaching,
but coverage alone cannot establish that. Do not let the hardware limit
silently choose the mix of first and later turns.

## Are the examples good teaching targets?

The first replies had a median of 10 whitespace-separated words, compared
with 14 on later replies. Nine of the first replies and 143 later replies
exceeded 50 words. A short target can still be generic or misleading.

After inspecting common opening phrases, we sampled one conversation from
each of 30 training groups for an exploratory review. Sort groups by
`key(314159, "opening-audit", group_id)`, take the first 30 and choose the
lowest `key(314159, "opening-record", record_id)` within each. Break ties
by the respective ID. The sample contains the problem, submitted work and
first teacher response. Keep all such text out of Git.

One AI reviewer labelled 19 openings as a general request to explain the
work, nine as specific to a quantity, relationship or step, and two as
other. Asking how the final answer was reached counted as general, even
when the number was repeated. Asking how an intermediate equation was
formed counted as specific. Fourteen replies addressed the student by a
name missing from the problem and submitted work. Eight of those were
also general requests.

An invitation to explain can be productive. The risk here is that the model
already sees the written work and the rubric rewards diagnosing an error.
Learning an unsupported name is another risk. **No target was removed or
rewritten.** These labels describe one small training sample. They establish
neither an error rate nor a model effect. Before choosing a policy, have
people inspect the openings with the visible inputs. Decide how to handle
unintroduced names and generic requests on training data alone. Preserve
the original data and document any later transformation and its coverage.

## Numerical checks on the Mac

- Two invented conversations used the real tokenizer, repeated text, a
  Unicode fraction, a one-token target, a ten-token target, prior teacher
  context and 21 padding tokens. To test the loss cheaply, remap their IDs
  one-to-one into 86 classes with deterministic scores. Compare MLX to a
  Python scalar calculation and analytic derivatives. All 259 excluded
  prediction positions had exactly zero gradient. All 11 teacher targets
  had a negative derivative for the correct class. Maximum absolute error
  was 1.22e-7 for loss and 1.59e-8 for gradients, within the 1e-5 threshold.
- On the actual 4-bit model, the one-token fixture used all 151,936 classes.
  The MLX callback and the scalar reference differed by 4.10e-7 or less.
  Gradients were tested on fixture scores only. No model gradient or
  optimizer step was run.
- All 904 original parameter tensors were frozen and retained by identity
  when attaching temporary rank-8 adapters. Only the 32 expected tensors in
  query and value projections of blocks 28–35 were trainable, 655,360 values
  in total. The maximum change in the synthetic input's logits was exactly
  zero at initialization. This checks initial wiring. The later pilot must
  still verify unchanged base weights after updates and adapter reload.
- MLX peak was 2.59 GiB. The OS estimated 3.81 GiB available at the GPU
  check, below the proposed 10 GiB training headroom. Recheck availability,
  pressure and swap before the [resource pilot](ENVIRONMENT.md#first-pilot-budget).
  This small forward check does not estimate training memory.

## Repeat locally

Requires the locked environment, [training data](DATA.md), converted model
and the [short practice input audit](SHORT_STUDY.md#reproduction).
Both audits use only the training partition. The last command requires
Metal access and uses synthetic chats without a dataset reader call.

```sh
.venv/bin/python -m scripts.prepare_data --verify
.venv/bin/python -m scripts.audit_targets
.venv/bin/python -m scripts.audit_openings
.venv/bin/python -m scripts.check_teacher_loss
```

All artifacts live under `results/phase4/`. The audits compare against
existing results before accepting a repeat. `openings/ai-notes.json` holds
the separate reviewer labels. The GPU check writes a timestamped record
with package versions, model receipt, source checksums and measurements.
No training command or saved adapter is created.
