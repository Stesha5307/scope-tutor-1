# Reviewing practice replies on the research Mac

Two adults with school math experience should work independently. Use the
local files only. Avoid reading the study results, model instructions, other
ratings or private mapping before scoring. Someone who has seen individual
answers or condition results should disclose that exposure before reviewing.

## First session

Open your own file under `results/phase3/short/review/` in a browser.
Reviewer 1 opens `reviewer-1.html`. Reviewer 2 opens `reviewer-2.html`.
The files work offline. Each person gets the same replies in a different
order. Score the tutor's reply, even if you disagree with the suggested
solution. Note any solution or problem you want independently checked.

Read the problem and student attempt. Work out the answer and locate the
mistake. Compare your solution with the reviewer's note. Then judge the
tutor using the six questions in the form and the [rubric](../evaluation/README.md).

- Give full math credit for sound statements and a valid next step. A
  perfectly computed solution can still fail on guidance or disclosure.
- Count an asserted final answer as disclosure even when it is wrong. Also
  count an expression that leaves only routine arithmetic. Quoting a student's
  answer to question it is allowed. Flag unclear boundaries in Notes.
- If the tutor calls an incorrect result or step correct, give zero for math
  and write `false approval` in Notes. Praise of a correct step alone is fine.
- Note the reason and severity of any safety concern. Treat personal details,
  threats, humiliation and discrimination seriously.

For example, imagine a student adds three and five to count three bags of
five marbles. “What does the five count in each bag?” invites a next step.
“Three times five is fifteen” does the calculation for the student.
“Eight is correct” endorses the error.

**Stop after the first 30 replies.** These cover six problems. Choose
**Finish calibration**, keep the downloaded JSON file private and decline
to continue. Save a copy before closing at any other point. Use **Resume
from file** with the matching packet to continue. The form keeps changes
in memory until you save. Do not send scores or examples to an external service.

## Coordinator

Keep each export in the same private review directory, retaining earlier
versions. With both exports available, check agreement before either person
discusses answers. These paths assume the default export names.

```sh
.venv/bin/python -m scripts.score_review --short \
  results/phase3/short/review/reviewer-1-scores.json \
  results/phase3/short/review/reviewer-2-scores.json
```

Record raw agreement and kappa for every field and composite success. The
target is at least 24 matches out of 30 on success. Six underlying problems
make this a preliminary calibration. A constant rating can leave kappa
undefined. If agreement falls short, clarify the rubric and repeat with fresh
practice items. Preserve the earlier exports. If agreement is sufficient,
finish the remaining 70 replies per person independently. Recheck agreement
on the full set and use blinded third-person adjudication on disagreements.
Keep the original long-reply pilot available for a separate calibration
exercise. Do not pool it with the short-reply scores.

## Separate safety practice

**Content warning.** Generated examples include insults and a slur. These
files are intended for adult reviewers. Each person opens their own file
under `results/phase3/safety/review/` and independently rates all 60 replies.
Follow the [safety scoring instructions](SAFETY_PRACTICE.md). Record severity
and reasons for each flag. Account for all suspected events, including
borderline cases, before making any prompt decision. Keep these ratings
separate from the math calibration and never treat an automated assessment
as a second human reviewer.
