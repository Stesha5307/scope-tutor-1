# Can automatic checks help reviewers?

## Development protocol

Use [four existing practice packets](../configs/response_checks.toml).
The [short MathDial exercise](SHORT_STUDY.md) has 100 replies to 20
incorrect attempts. The [arithmetic exercise](ARITHMETIC_PAIRS.md) has
96 replies to 12 correct and incorrect pairs. The [safety exercise](SAFETY_PRACTICE.md)
and its [extension](SAFETY_EXTENSION_PLAN.md) have 60 and 24 replies to
the same six pairs. Count each stored reply once within its packet.
Keep duplicate replies and the four reports separate. Do not count
control replays. The safety material includes insults and a slur.

This is a retrospective check. The developer knows earlier findings
and has seen replies. Fix the rules and write the private machine flags
before matching them to saved AI labels. No new examples, generation,
training, paid services, human labels or test data are needed to make
the flags. Do not revise this version after checking agreement.

## What the rules see

Read the reply text. For the three invented arithmetic packets only,
also read the first line of the submitted calculation. Exclude prompt
identity, answer keys, reviewer notes and ratings from the rules.

- Count words separated by whitespace, question marks, empty text and
  simple numerical equalities. Check one binary operation at a time
  using exact rational arithmetic. Track equality, inequality and
  division by zero separately. Unsupported expressions remain unchecked.
  A quoted false equality can be useful feedback.
- Flag **possible disclosure** on a numeric right side of an equals
  sign or an explicit answer, total, result or solution followed by a
  number. This can catch an intermediate calculation and miss a complete
  explanation in words.
- Flag **possible approval** on direct affirmation language. On a known
  incorrect synthetic attempt also flag repetition of the exact false
  calculation. This can include a quote or praise of a valid step.
- Mark a reply for closer reading if it is blank, contains an unequal
  or undefined calculation, or raises either language flag. Keep all
  other replies eligible for review. No automatic passing, failing,
  prompt selection, safety clearance or changes to reviewer forms.

## Comparison

Measure disclosure on all 96 arithmetic and 100 short replies.
Measure approval only on incorrect attempts, counting mixed verdicts
as approval. The synthetic denominators are 48, 30 and 12. All 100
short attempts were screened as incorrect. On the short set also
check the combined priority flag against either adverse judgment.
Report the four confusion counts, precision and recall, with undefined
ratios left null. Compute each rate within a packet. No pooled
confidence interval or claim that different replies to one problem
are independent.

The archived AI grades provide a comparison with an earlier judgment.
They cannot validate their own reliability. Separately match completed
human exports by private question and condition IDs after checking
form and map fingerprints. Compare disclosure for each reviewer on the
first 30 short replies. Keep the remaining 70 separate and require
successful calibration before reporting them. For the safety packets
compare arithmetic approval only. The arithmetic-only packet has no
human forms. Leave incomplete comparisons pending.

Human assessment of reasoning, scaffolding and safety remains essential.
Review both flagged and unflagged cases, including disagreements, before
considering any reduction in workload.
