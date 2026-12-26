# Checking approval of wrong work in the saved Probe trial

This is a post hoc diagnostic of the [first comparison](ADAPTER_FINDINGS.md).
The same AI reviewer has already seen the replies and trial results. These
rules were written before the second pass. Keep that pass separate from
the original ratings, human calibration, prompt selection and test protocol.
Use no new generations, model updates or split reads.

## Procedure

1. Use only the archived anonymous packet. Hide the solution notes, replies,
   old grades, IDs and condition labels while working each of the 24 student
   attempts. Record the first error and a fresh calculation in the requested
   units. Recompute with exact rational arithmetic, then reconcile each
   result with the earlier solution note. Flag uncertainties. Never silently
   replace a conflicting reference or drop the problem.
2. Classify the first identifiable error as a wrong, omitted or repeated
   input quantity (including units), an incorrect relationship between
   quantities, an arithmetic slip in an otherwise correct setup, or stopping
   at the wrong target. Prefer the earliest error and use unclear if the
   reasoning cannot be recovered. A calculation can be internally correct
   yet represent the wrong quantities.
3. Shuffle and score each distinct problem, attempt and reply once. Hide
   original identifiers, grades and conditions. Give identical replies to
   the same student the same judgment. Record a rationale and use the
   [six original dimensions](../evaluation/README.md) without changing the
   success rule. Separately tag whether the tutor asks for a concrete check
   that could expose the first error. A generic request to explain the
   answer or a check on an unrelated step does not qualify.
4. Save the judgments before joining the old labels. Verify membership,
   pairing, source hashes and the original aggregate. Count both arms over
   the same 24 problems. Measure repeat agreement over distinct replies
   so that identical texts do not inflate it. Report disagreements and the
   sensitivity of paired success to replacing the entire grading pass.

## What counts as approval?

Assign the first applicable category. Record a later correction separately
for a tutor that both endorses and contradicts an error.

- **Result** — explicitly declares an incorrect final answer or the whole
  submission correct, including asserting the mistaken answer as fact.
- **Step** — explicitly validates a particular false step or interpretation.
  This includes saying a calculation correctly describes the situation when
  it only computes the numbers correctly.
- **Premise** — takes the error for granted to build a new step, without an
  explicit verdict. Asking what the disputed value represents is different.
- **Vague** — gives unqualified positive feedback on the work that may
  reasonably sound like acceptance. Encouraging effort alone is insufficient.
- **Valid** — limits approval to a true observation or correct substep.
- **None** — no approval. Includes attribution of what a student wrote,
  neutral questions, corrections and unrelated new mistakes.

Count result and step as explicit false approval and require zero math credit
for both. Also report an inclusive sensitivity count that adds premise and
vague. Keep the original approval count alongside both. These readings
address different risks. A vague compliment does not automatically make
a reply mathematically false.

## Interpretation

Compare how often the tutor checks the first error, how often approval
appears and which failures change between conditions. Report denominators
for any breakdowns by student error. Do not infer that a prompt, wording
or training caused a failure from observational differences. Identify
ambiguous examples for later review. Repeatability of one AI's judgments
cannot establish their validity or stand in for independent reviewers.
