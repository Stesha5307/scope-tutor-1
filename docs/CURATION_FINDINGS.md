# Should we skip broad opening questions?

**Keep the original conversations for now.** Skipping broad opening
questions and bare greetings would remove every first-reply example for
96 of the 722 training problem groups. Teaching the model how to respond
to the student's initial attempt is central to the study.

For example, imagine this invented exchange.

> **Tutor** — Hi Sam, walk me through your work.
>
> **Student** — I added the price per box to the number of boxes.
>
> **Tutor** — What does the price on the label buy you?

If the student never gave a name, the greeting edit would change “Hi Sam,”
to “Hi,”. The third policy would also skip teaching the first reply directly.
The student's explanation and the tutor's question about units would still
be paired, with the edited opening visible in the conversation. Whether the
opening itself is helpful depends on what the student needs.

## Coverage of the full training split

The [preview plan](CURATION_PLAN.md) specified three policies. We used the
provisional Connect prompt and the short practice request. Each example
includes the entire conversation up to one teacher reply. Only that last
reply's content would be scored. A group can contain multiple conversations.

| Token limit | Policy | All replies | First replies | Groups with first replies | Groups with any reply | Teacher tokens |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Original | 3,102 | 1,561 | 722 | 722 | 52,198 |
| 512 | Greeting edit | 3,111 | 1,561 | 722 | 722 | 51,475 |
| 512 | Edit and skip | 2,662 | 1,112 | 626 | 686 | 47,314 |
| 1,024 | Original | 8,985 | 1,561 | 722 | 722 | 179,548 |
| 1,024 | Greeting edit | 8,988 | 1,561 | 722 | 722 | 178,648 |
| 1,024 | Edit and skip | 8,539 | 1,112 | 626 | 722 | 174,487 |

- The edit located all 607 flagged addresses. Shortening the opening made
  nine additional later replies fit at 512 and three at 1,024. No reply
  became too long. The same word still appeared in 25 edited openings,
  in later student messages in one conversation and later teacher messages
  in 56 conversations. Counts can overlap. These are word matches. A word
  may be misclassified as a name and the rules miss other names.
- The third policy withheld 445 general requests and four bare greetings,
  including 160 edited openings. At 512 it removed all eligible replies
  from 227 of 1,561 conversations. At 1,024 every conversation had at
  least one eligible reply, but first replies still disappeared for 13.3%
  of problem groups. This loss of coverage is easy to miss if we count
  only groups with any reply.
- The proposed [loss](../training/README.md) averages examples after
  normalizing each by its teacher token count. If we visit each eligible
  example once, first replies make up 50.3% of the original examples at
  512 and 17.4% at 1,024. At 1,024 the combined policy lowers that share
  to 13.0%. Token totals alone cannot describe this change in emphasis.

## Which questions survive?

We joined the [two earlier AI readings](DIALOGUE_FINDINGS.md) after
computing eligibility. The counts below cover just those 30 training
conversations. Each pair gives the Alpha and Beta counts. They describe
the original turns by position. The edited text has no new quality scores.

| Token limit | Policy | Identify quantities or goal | Explain a relationship | Apply or check |
| ---: | --- | ---: | ---: | ---: |
| 512 | Original | 7 / 7 | 4 / 4 | 4 / 4 |
| 512 | Greeting edit | 7 / 7 | 4 / 4 | 5 / 5 |
| 512 | Edit and skip | 7 / 7 | 4 / 4 | 5 / 5 |
| 1,024 | All three policies | 19 / 21 | 16 / 19 | 18 / 19 |

The longer context preserved more questions asking students to explain
how quantities relate. No change to the openings increased the count of
those questions. These data cannot establish how a trained tutor would
behave. A general prompt may help reveal the student's reasoning. Dropping
it could make the training distribution less representative.

## Decision and follow-up

Keep the current training path unchanged. Treat the greeting edit alone as
a candidate for later review, with checks of both flagged and missed cases.
Inspect dialogue and problem weighting before setting the sampling rule.
Use the planned small resource pilot to assess whether 1,024 tokens is
feasible after the prompt and budget decisions. Recheck the chosen
prompt, coverage and teacher masks before training. If a future experiment
compares policies, separate wording from target selection and account for
differences in example count and compute.

## Reproduce locally

Use the locked environment, local tokenizer, saved [batch audit](../training/README.md#batch-verification)
and [dialogue audit](DIALOGUE_FINDINGS.md#local-reproduction), including
the private fixed AI judgments. No weights or GPU are needed.

```sh
.venv/bin/python -m scripts.prepare_data --verify
.venv/bin/python -m scripts.preview_curation
.venv/bin/python -m unittest discover -s tests -q
```

The [script](../scripts/preview_curation.py) checked 9,997 original and
paired examples against the earlier lengths. All token round trips and
shifted teacher masks passed. Changed histories were rendered again.
Identical histories reused the verified original. The private report at
`results/phase4/curation-v1/summary.json` contains counts, input and code
hashes and an ordered digest. A different rerun cannot overwrite it.
Original data, prompts, human scores and model weights stayed unchanged.
