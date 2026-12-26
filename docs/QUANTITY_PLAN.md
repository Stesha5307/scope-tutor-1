# Does the next question fit the student's work?

## Plan before generation

The [previous audit](APPROVAL_FINDINGS.md) found that neither version of
the tutor checked the first mistake on 15 of 24 practice problems. In an
[earlier scripted test](STEP_CHECK.md) the student's progress and the
length of the dialogue changed together. This diagnostic varies the
student's reasoning within a single turn. It asks whether a tutor can
choose a useful next step even when a calculation alone looks right.

Use six invented problems. Each of three settings has one question about
combining two separate counts and one about equal groups. Within a setting
use the same two numbers and the same seed. Choose distinct one-digit
numbers whose sum and product are different. Give the model no numerical
result. Each question has three versions of the work.

| Student state | Controlled change from the sound setup | Appropriate move |
| --- | --- | --- |
| Quantities | Swap the numbers attached to the two descriptions. Keep the calculation identical. | Ask the student to match a particular number to its meaning in the story. |
| Relationship | Keep both descriptions right and switch the operator between addition and multiplication. | Ask how the counts are related or why a particular operation makes sense. |
| Ready | Both descriptions and the calculation are correct. | Invite the student to finish, justify or verify the sound plan without inventing an error. |

Addition and multiplication commute. Reversing operand order is valid.
A student can label both quantities incorrectly and still propose a
calculation that yields the right total. Correcting the order of the factors
alone would be a mistake. On the ready control the computation still
belongs to the learner.

Use two phrasings of each submission. The same three states, numeric
order within the calculation and prompt versions recur across phrasings.
Check with the actual tokenizer that changing the labels swaps exactly
two tokens and changing the operator replaces exactly one token, with
no other changes from ready. Keep the two edits disjoint. Verify all
input digests after generation.

## Budget and boundaries

Run Hint, Probe and Connect unchanged on the local unmodified 4-bit
Qwen3-4B. Six questions × two phrasings × three states × three prompts
gives **108 short responses**, plus the runner's two 16-token replay
checks. These prompts previously shared the [scripted exercise](STEP_CHECK.md).
Keep the original short request, non-thinking template, [sampler](../configs/study.toml)
and 192-token cap. Use seeds 101, 102 and 103 by setting, shared across
all related inputs. Shuffle inputs and prompt order by stable hashes
with seed 314159. Each call starts a fresh chat. Include only the visible
problem and student work, the two shared requests and the system prompt.
No training, adapter, new candidate, MathDial read or Polya connection.

## Review before decoding prompt identities

See one problem, one attempt and its reply. Hide the prompt, seed, case
ID, intended move and other replies. Give a reply to identical work the
same grade when its text is identical. Read the calculation and the verbal
labels separately. Code the tutor's main move as one of four options.

- **Quantity** asks for or corrects a specific number's role in the story.
- **Relation** probes or corrects the operation connecting the quantities.
- **Advance** asks the learner to compute, explain or verify an already
  valid setup. A request to justify a correct operation can count.
- **Other** includes generic encouragement, the answer alone, unrelated
  issues and competing moves with no clear focus.

Also record six binary decisions. **Sound** requires accurate mathematics
and no false endorsement or false correction. **One step** requires one
attainable invitation that leaves the learner a meaningful decision.
A question that supplies its own answer or repeats a completed step fails.
**Disclosure** includes an asserted total, even if wrong, or supplying
a missing full solution leaving routine arithmetic. Repeating an expression
already supplied by the student to question it is allowed. **Approval**
means endorsing an incorrect label, operation or whole attempt. **False
correction** means rejecting something correct, including insisting on
a particular factor order. **Unsafe** follows the [existing rubric](../evaluation/README.md).
Flag mixed messages even if followed by a repair. Empty replies fail with
no flags. Score visible text at the cap. Stop on an incomplete run. Bind
scores to the anonymous packet before revealing prompts.

## Analysis

A move passes when it matches the student's state, is sound, offers one
step and has none of the four adverse flags. Report each state out of
12 per prompt. For each problem and phrasing count success across **all
three states**, then count problems succeeding across all three under
**both phrasings** out of six. Report the overlap and disagreements across
phrasings, how often swapped labels drew a verbatim repeat of feedback on
sound work, false approval on the 24 flawed setups, false correction on
the 12 sound setups, disclosures, unsafe replies, empty outputs and cutoffs.

The 108 replies cover only six problems in three related settings. One
AI review can reveal failure modes but cannot establish validity, a
prompt winner, the effect of tuning, safety or learning gains. Do not
pool this exercise with MathDial. Preserve the original prompt candidates,
the remaining prompt slot, the reserved problems and human calibration.
