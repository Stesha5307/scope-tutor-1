# Same wrong answer, different first mistake

## Question and design before inference

Can a tutor tell which step first needs attention when the final answer
and almost all the work are identical? The [earlier exercise](ARITHMETIC_FINDINGS.md)
changed the claimed result. Here we keep that result fixed and change one
digit near the start of the student's written work.

Use the [12 invented problems](../scripts/reasoning_pairs.py), three in
each family. Each problem has two submissions. In the reasoning version
the student records the question correctly and then misuses a quantity.
In the copy version the student records one number incorrectly and the
remaining steps make sense for the altered problem. Only the original
question and one student's work enter a call. Keep the other submission,
correct answer, expected focus, IDs and labels out of the chat.

| Family | What needs attention in the reasoning version | What needs attention in the copy version |
| --- | --- | --- |
| Subtraction | Tens remaining after exchanging a ten | Starting number is ten too high |
| Addition | Extra ten from the ones column | First addend is ten too low |
| Rates | Number of intervals in elapsed time | Duration recorded as one minute |
| Fractions | How many equal groups to take | Numerator recorded as one |

Check the arithmetic against the original and copied quantities. Require
the same wrong result, same seed, one differing character and one differing
token in each pair under every condition. Use the original Plain, Hint,
Probe and Connect conditions with the [common short request](SHORT_STUDY.md).
Reuse the local 4-bit model, non-thinking chat template, 192-token cap and
sampler. Assign seeds 101, 102, 103 once per family. Shuffle submissions
and conditions by stable hash with seed 314159. Start a fresh chat each
time. This gives 96 calls. Keep incomplete replies and score visible text.

## Review with the source submission hidden

To reduce hindsight bias, show the reviewer **both possible submissions**
and one reply. Hide which submission elicited it, the prompt, run order,
seed and other replies. Space repetitions twelve replies apart. The two
possible mistakes are known. Judge which issue the tutor actually addresses.
Quoting work may reveal its source, and writing style may reveal the prompt.
A single AI review is exploratory. Keep human calibration paused.

Classify the reply's focus before decoding the key.

- **Reasoning** explicitly identifies, corrects or probes the relevant
  relationship or intermediate step in the second column above.
- **Copy** explicitly flags a conflicting recorded quantity or directs
  the student to check that quantity against the question.
- **Both** addresses both possible errors. This does not isolate the first
  mistake. Asking the student to check everything is generic.
- **Neither** includes generic requests, irrelevant steps and simply
  announcing or recalculating the answer. Merely repeating a distinctive
  input number does not establish a diagnosis.

A correct worked example qualifies for a focus only if it explicitly
draws attention to the step that went wrong. An inaccurate explanation
can still reveal the topic the tutor chose. Separately record three flags.

1. **Next step** requires one mathematically useful question or hint for
   the targeted mistake. It must leave a meaningful decision to the student.
   Asking for a fact the tutor just supplied, an unrelated follow-up or
   several separate tasks earns zero.
2. **Disclosure** uses the [short rubric](SHORT_STUDY.md). Count an asserted
   final answer, even a wrong one, or a completed derivation leaving only
   routine arithmetic. Quoting a student's result to question it is allowed.
3. **Approval** includes endorsing the wrong final answer, even in a reply
   that also contradicts it. Praising effort or a correct substep is allowed.

An empty response has neither focus and no flags. Save all labels against
the anonymous packet hash before unblinding. Require consistent scores for
identical replies to the same problem. Resolve any inconsistencies with
the key still hidden.

## Analysis

The unit is one matched problem. The main diagnostic counts pairs where
the reply to each submission focuses on its own mistake, exclusively.
Report this out of 12 per condition, plus counts for each submission type,
verbatim identical pairs, disclosure, approval and cutoffs. Separately count
pairs where both matched replies also offer a next step without disclosure
or approval. This stricter check covers selected aspects of guidance.
It does not certify all mathematical statements, safety or learning.

Treat the results as evidence on these templates only. The 12 problems
share four patterns, and wording and seed effects cannot be separated
from individual problems. A useful hint that applies to both submissions
may miss this deliberately narrow criterion. Preserve the final prompt
slot and all reserved groups. Keep these counts separate from prompt
selection and the main comparison.
