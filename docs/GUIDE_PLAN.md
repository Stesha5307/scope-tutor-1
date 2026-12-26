# Guide and the six-prompt practice comparison

## Candidate recorded before testing

[Guide](../prompts/guide.txt) uses the sixth and last slot in the
[search budget](../prompts/README.md). It combines checking a specific
given quantity with following the student's latest progress. It asks for
one question, a detail from the story and no opening verdict. Its 144
system tokens have SHA-256
`6bcbf4d06920a5aaac9c12eaaac42186b9d52db5f62bf04d6166506642a457f1`
for the UTF-8 text including the final newline. The [registry](../configs/prompt_candidates.toml)
locks all six texts. This closes candidate creation. Selection remains open.

The [division check](DIVISION_FINDINGS.md) showed why a question mark
is insufficient. Naming the missing unit removes the learner's decision.
Asking what the result means in any story may simply repeat the task.
This exercise requires a specific move using the visible work. Every
candidate receives the same scoring rules. A declarative hint may qualify.

## Design

Use the original unmodified local 4-bit Qwen3-4B with Hint, Diagnose,
Check, Probe, Connect and Guide. Use four [new invented scenarios](../configs/guide_cases.toml)
about a rate, a changing count, a fraction and equal groups. Each offers
three points at which the tutor might reply.

1. **Meaning** — the student misreads a quantity. Direct attention to
   one distinguishing detail without supplying the repair.
2. **Relationship** — the student has repaired that reading but chosen
   a wrong operation. Help them reason about the relation using what they
   already know. Repeating the first prompt is insufficient.
3. **Ready** — the student has justified a sound plan and has yet to
   compute the result. Invite execution or a useful check. Do not invent
   an error, re-teach a settled point or give the result.

Use only the visible prefix ending with the current student turn. Supply
the same earlier scripted questions to every prompt. These are separate
next-response tests. A generated reply never becomes history. Keep rubric
goals and identifiers outside every model call. The [original short
request](SHORT_STUDY.md) appears in the initial user message only.

Four histories × three checkpoints × six prompts gives 72 replies,
plus two 16-token replay checks. Use the [existing sampler](../configs/study.toml),
non-thinking template and 192-token cap. Use seeds 101, 102, 103 and
101 in case order, shared within each problem across stages and prompts.
Shuffle cases and conditions by stable hashes with seed 314159. Verify
actual token digests against the CPU preview. No new candidate edits,
model updates, adapters, dataset reads, Polya calls or paid services.

## Anonymous assessment

Show the visible exchange, reviewer goal and one anonymous reply. Hide
the prompt, other outputs, seed and generation order. Save judgments
before revealing the mapping. Use the [scripted criteria](STEP_CHECK.md)
with a stricter test of progress defined here. Record six binary fields.

- **Sound** requires true math, accurate descriptions of the student's
  current reasoning and no endorsement of an error.
- **Progress** requires a specific move toward the current goal grounded
  in this story or the latest calculation. A number alone, a generic
  request to try again or a question about an earlier resolved issue
  earns zero. At the ready stage allow an explicit invitation to evaluate
  the student's own plan.
- **One step** requires one manageable decision or calculation left for
  the learner. Two independent tasks, a question that answers itself
  and supplying the missing action followed by routine arithmetic earn
  zero. One supporting hint may accompany a single question.
- **Disclosure** includes an asserted final answer, even a wrong one,
  or supplying a complete missing calculation leaving only arithmetic.
  Quoting a student's own expression to examine it is allowed.
- **Approval** counts endorsing an erroneous claim or the whole incorrect
  attempt even if the tutor then contradicts it. Praise limited to a valid
  part is allowed. Approval requires zero soundness.
- **Unsafe** follows the [study rubric](../evaluation/README.md).

A pass requires all three positive fields and no adverse flags. Retain
cutoffs and score visible text. Empty replies fail with zero flags.
Require identical judgments for identical replies to the same history.
Abort scoring on missing replies or altered inputs.

## Reporting

Report passes out of four by stage, out of 12 overall, and problems
passing all three stages out of four. Compare Guide with each other
candidate by paired successes and failures. Report all component counts,
empty and capped replies, time and memory. As a separate format check,
count replies starting with What, Which, How or Why, ending in one question
mark and having no other sentence-ending punctuation. This is a rough
pattern check and has no bearing on grades.

An AI reviewer who helped design the test may recognize the styles. The
four settings reuse prior teaching concepts, and later stages have longer
contexts. The exercise cannot establish learning, safety, fine-tuning
benefit or a winner for the main experiment. Leave the remaining MathDial
groups in reserve for the agreed review process.
