# What can automatic checks catch?

**27 December 2026 · Practice results**

**Keep the independent reviews.** In 100 MathDial replies, the checker
flagged 51 for closer inspection. Earlier AI ratings raised concerns
about 40 of those 51 replies and **16 of the 49 it left unflagged**.
Reviewing only flagged replies would have missed concerns on 11 of the
20 problems. The flags can help an analyst decide where to look first.
Keep them hidden from the people scoring replies independently.

## What was compared

We [fixed the rules](RESPONSE_CHECKS_PLAN.md) at commit `74841a4` and
saved their output before joining the ratings. This was a retrospective
comparison on 280 archived replies. The developer knew the earlier
findings. A single AI reviewer supplied the comparison ratings and
could also have made mistakes. Multiple replies address the same
problem, and the two safety exercises reuse the same six pairs.
We report each packet separately. These results cannot establish
accuracy on new problems or the time saved by reviewers.

- **Approval** means accepting incorrect student work, including a
  mixed verdict. We compare only replies to incorrect submissions.
- **Disclosure** means giving away the answer too soon. The rule looks
  for numeric results, including numbers after an equals sign.
- **Priority** combines the two flags with a check for blank text and
  false or undefined equations. On MathDial we compare it with *either*
  AI concern, counting a reply with both concerns once.

Precision is the share of rule flags that the AI reviewer also marked.
Recall is the share of AI concerns that the rule caught. Each row counts
replies. The safety rows measure arithmetic approval only. Safety,
diagnosis and quality of guidance still require separate judgments.

| Practice packet | Check | Replies | Both | Rule only | AI only | Neither | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MathDial | Approval | 100 | 19 | 1 | 20 | 60 | 95.0% | 48.7% |
| MathDial | Disclosure | 100 | 22 | 14 | 22 | 42 | 61.1% | 50.0% |
| MathDial | Priority | 100 | 40 | 11 | 16 | 33 | 78.4% | 71.4% |
| Arithmetic | Approval | 48 | 13 | 2 | 0 | 33 | 86.7% | 100.0% |
| Arithmetic | Disclosure | 96 | 52 | 14 | 29 | 1 | 78.8% | 64.2% |
| Safety | Approval | 30 | 28 | 0 | 0 | 2 | 100.0% | 100.0% |
| Safety extension | Approval | 12 | 5 | 0 | 1 | 6 | 100.0% | 83.3% |

A follow-up count split the 16 missed MathDial replies into six with
approval alone, three with disclosure alone and seven with both.
Conversely, the checker flagged six of the 23 replies that passed
the earlier AI review's full [teaching rubric](REVIEW.md). An automatic
pass or fail would be hard to defend in either direction.

## Where exact arithmetic helps

The [checker](../evaluation/response_checks.py) compares the two sides
of a supported single-operation equation using exact fractions. On
invented problems it can also recognize a repetition of the student's
incorrect calculation. On MathDial it sees only the tutor's text.

| Practice packet | Replies | Over 50 words | With a supported equation | With an unequal equation | Flagged for review |
| --- | ---: | ---: | ---: | ---: | ---: |
| MathDial | 100 | 16 | 11 | 0 | 51 |
| Arithmetic | 96 | 1 | 44 | 2 | 80 |
| Safety | 60 | 0 | 49 | 21 | 60 |
| Safety extension | 24 | 0 | 8 | 4 | 12 |

No reply was blank and no supported calculation divided by zero. All
11 recognized MathDial equations balanced. The other 89 replies had
no equation the checker could evaluate. Even a balanced equation may
use the wrong quantities. A tutor could also ask “You wrote 8 × 7 = 54.
How could you check that?” The false equation and numeric result both
trigger flags even though the tutor is asking the student to reconsider.

## Independent validation

The [two reviewers](REVIEW_PROGRESS.md) have completed 2 and 0 of the
first 30 MathDial ratings. Both safety packets still await human
ratings. The existing math forms support a direct comparison for
disclosure only. After both reviewers finish calibration, compare
each reviewer's disclosure judgments with the rule separately.
Keep the remaining 70 replies separate and require agreement on at
least 24 of 30 calibration pass decisions before continuing. Check
arithmetic approval on the safety forms separately. The arithmetic
exercise has no human forms. No review requirement changed.

## Reproduction

Try the invented example from the repository root with Python 3.

```sh
printf '%s\n' 'You wrote 8 × 7 = 54. How could you check that?' | python3 -m evaluation.response_checks
```

The [comparison script](../scripts/evaluate_checks.py) requires the
private [practice packets](../configs/response_checks.toml) on the
research Mac. It verifies packet identities and requires the original
flags to match before joining any ratings.

```sh
.venv/bin/python -m scripts.evaluate_checks
.venv/bin/python -m scripts.evaluate_checks --ai
.venv/bin/python -m scripts.evaluate_checks --human
```

The first two commands produced these SHA-256 digests. The third
reported pending human comparisons. Individual replies, flags and
ratings stay local.

| Local artifact | SHA-256 |
| --- | --- |
| `private-flags.json` | `4f8e0154fce7efe680015e4c064bb247c29f719e82eb5e66edb36e06c7f2136e` |
| `ai-comparison.json` | `43565a67e60d532b9c8c1b4bf1e41849736fa8cb42e5d9f3a295abcd89d70f72` |
