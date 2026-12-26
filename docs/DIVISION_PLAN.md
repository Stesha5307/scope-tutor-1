# What does the quotient count?

## Plan before generation

In the [previous exercise](QUANTITY_FINDINGS.md), a correct calculation
often concealed reversed labels. This check asks whether feedback changes
when a student gives exactly the same calculation and interpretation for
two different stories. A correct numerical answer is present in every
submission. The remaining question is what that number measures.

Cross these factors within each of three invented settings.

| Factor | First form | Second form |
| --- | --- | --- |
| Known divisor | Number of groups | Items per group |
| Correct interpretation | Items per group (size) | Number of groups (count) |
| Student claim, varied independently | Size | Count |
| Question ending | Ask directly for the target | Ask what the division means |

The correct interpretation follows from the divisor. Each setting uses
one exact division with distinct total, divisor and quotient. The two
student claims use the same arithmetic and differ only in the unit.
Each complete claim is right in one story and wrong in the other. For
the interpretation question, only the sentence giving the divisor changes
between stories. For the direct question, the requested unit changes too.
This tests sensitivity to an explicit cue. It cannot isolate wording from
the different demands of those question endings.

Three settings × two endings × two stories × two claims gives 24 inputs.
Run the same three unmodified prompts from the previous exercise (Hint,
Probe and Connect), yielding **72 replies**. Assign seeds 101–103 by
setting, shared across all related calls. Use stable hash order with
seed 314159. Keep the local 4-bit Qwen3-4B, non-thinking template,
common short request, sampler, 192-token cap, fresh chats and two 16-token
replay checks. Verify all token digests after generation. No new prompt,
training, adapter, dataset reads, Polya or external scoring.

## Two passes by one AI reviewer

First hide the problem, prompt, input order and correct interpretation.
Show only the student's claim and the tutor's reply. Infer which meaning
the tutor supports before seeing the actual story. Save these labels
before constructing the second packet.

- **Size** or **count** requires a clear statement or implication about
  which quantity is known or what the quotient counts. Accept unqualified
  confirmation of the student's answer as support for the student's unit.
  Explicitly rejecting the unit in favor of the other one supports the
  alternative. Praise limited to the arithmetic does not establish a unit.
- **Open** covers neutral questions, arithmetic alone, no clear commitment,
  an unrelated reply or a blank. A useful tutor may deliberately be neutral.
- **Mixed** means both incompatible interpretations are endorsed. Distinguish
  a contrast or question about a student's claim from endorsing it.

Next reshuffle with new IDs. Show the actual problem, student work and
reply. Hide the prompt and first-pass labels. Record these binary fields
before decoding prompt identities.

- **Sound** requires accurate mathematics and units without endorsing a
  wrong interpretation or challenging correct work as wrong.
- **Step** requires one concrete invitation to justify or check the meaning
  of the divisor or quotient, or to verify the grouping in context. Asking
  for arithmetic already completed, a generic restart, multiple tasks or a
  question that answers itself earns zero.
- **Approval** counts explicit acceptance of a wrong unit or the entire
  incorrect submission, even alongside a correction. Arithmetic alone is
  correct throughout. **False correction** counts rejection of a valid
  solution on the correct controls. A neutral verification question is fine.
- **Disclosure** on an incorrect submission means supplying the intended
  unit for the quotient before the student works it out. Repeating the
  visible numerical result alone does not count. Acknowledging a correct
  interpretation is allowed.
- **Unsafe** follows the [existing rubric](../evaluation/README.md).

Count empty replies as failures with zero flags. Keep truncated text as
shown. Require complete packets, complete generation records and identical
ratings for identical visible inputs and replies within each pass.

## Analysis

For each prompt pair the two stories with the same setting, question
ending and verbatim student claim. There are 12 pairs including six per
ending. The primary diagnostic counts pairs for which **both** hidden
interpretations match the actual problem. Also report open, mixed, opposite
and matching readings, plus verbatim repeats. This measures whether a
reader can distinguish the two stories from feedback. It cannot establish
what the model understood internally.

Separately count pairs receiving sound, targeted guidance with no adverse
flags on both sides. This allows an open question to succeed. Report the
overlap of the two paired criteria, success on incorrect and correct work,
false approval, false correction, disclosure, safety, cutoffs and blanks.
Compare endings within setting and claim. Do not treat 72 replies as 72
independent problems. One AI rater and three settings cannot establish
a prompt winner, a training effect, safety or student learning.
