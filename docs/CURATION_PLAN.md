# Training data preview v1

This exploratory check follows the [dialogue audit](DIALOGUE_FINDINGS.md).
We already know the flag counts and the two AI readings. We want the tutor
to help students identify quantities, reason about their relationship and
try the next step. A general invitation to explain can also be useful.
There is no human judgment that any particular example should be removed.

## Three comparisons

Use only the locked training records, the provisional Connect prompt and
the short practice request. Compare complete examples at 512 and 1,024
tokens. The first comparison is the unchanged reference for any future
decision. The two alternatives exist only in memory.

1. **Original** retains every complete teacher reply that fits.
2. **Greeting edit** uses the existing [opening flags](../training/opening_flags.py).
   When a flagged single name is absent from both the problem and the
   student's work, locate the initial greeting and name in the original
   text. Delete just the address and its separator, keeping the greeting
   word and following punctuation. For example, “Hi, Sam! Which quantity
   is a rate?” becomes “Hi! Which quantity is a rate?” Leave an unmatched
   span unchanged and count it. Make the same edit in later history.
   Leave all later turns alone, even if they repeat the name.
3. **Edit and skip** also withholds the first example when the whole
   original request matches the narrow general rule or the edited text
   consists only of Hi, Hello, Hey or Dear and optional punctuation.
   Keep that opening as context for every later turn. Preserve all student
   replies. Never substitute an invented teaching question.

## Checks and decision criteria

- Make the decision from the visible problem, work and first reply alone.
  No grading fields, subsequent messages, sample labels or hidden profiles
  can affect it. Count repeats of the removed word separately in the rest
  of the opening, later student messages and later teacher messages.
  This is a limited wording check. It cannot anonymize a dataset.
- Reconstruct the existing Connect length ledger and check the unedited
  version against it. Render changed examples again with the pinned local
  template. Require zero unexpected changes to the prefix or later replies,
  exact token round trips and zero incorrect shifted teacher masks.
  Overlong sequences are excluded whole. No clipping or partial credit.
- Count eligible first replies and their problem groups separately from
  all replies, dialogues, groups and teacher tokens. Count every newly
  fitting and lost example from editing alone, then count exclusions.
  Compare the sampled identify, relationship and application questions in
  both saved AI readings only after determining eligibility.
- A loss of first-reply problem coverage matters because the main outcome
  scores first replies. Any such loss requires a rationale before adoption.
  Keep the original data as the default. A transformation also needs human
  checks of changed and missed cases, a frozen prompt, repeated coverage
  and training checks, and a separate decision on the training budget.
  No part of this preview authorizes training or changes the A–D study.
- Save only counts and reproducibility metadata in a private local report.
  Record an ordered digest of decisions and lengths. Never export edited
  dialogues, token sequences or names. This check cannot measure changes
  in tutoring quality, correctness or safety.
