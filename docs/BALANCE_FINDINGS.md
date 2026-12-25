# Balancing first replies and follow-ups

**Try equal weight per problem group if the longer context fits the Mac.**
With the provisional Connect prompt at 1,024 tokens, divide each group's
weight evenly among its eligible teacher replies. This gives 19.1% of
the total weight to starting a conversation and 80.9% to guiding the
student through later steps. These percentages follow from the data.
They do not tell us the best way to teach.

Imagine two problems. One has two teacher replies and the other has ten.
If every reply counts equally, the second problem counts five times as
much. With equal group weights each problem gets half of the total. Both
replies in the first group then count for 25% each. Each of the ten in
the second counts for 5%. All twelve examples remain.

## What fits

We used the original [verified examples](../training/README.md#batch-verification)
and the five [planned rules](BALANCE_PLAN.md). Every rule counts each
eligible teacher reply once. All 722 groups and 1,561 conversations are
represented at both limits. Groups are the linked components used for
[leakage control](DATA.md#construction-rules). A group can include
multiple attempts or closely related questions.

| Token limit | Complete replies | First | Second | Third or later | Conversations with only a first reply | Groups with no follow-up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 3,102 | 1,561 | 971 | 570 | 590 | 153 |
| 1,024 | 8,985 | 1,561 | 1,561 | 5,863 | 0 | 0 |

A limit of 512 removes every follow-up from 590 conversations. Changing
weights cannot bring these replies back. At 1,024 all conversations have
at least one follow-up, including 25 with exactly one.

## How the same replies count under each rule

Turn gives every reply equal weight. Group divides equal group totals
among replies. Dialogue also gives each conversation in a group equal
weight. Third and Half reserve that fraction of a conversation's weight
for the opening when at least one follow-up fits. The table gives shares
of the total objective. Displayed shares are rounded independently.

| Limit | Rule | First | Second | Third or later | Largest vs smallest group | Heaviest reply vs Turn | Share of heaviest 1% |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Turn | 50.3% | 31.3% | 18.4% | 16× | 1.00× | 1.03% |
| 512 | Group | 59.3% | 28.2% | 12.5% | 1× | 4.30× | 4.43% |
| 512 | Dialogue | 63.5% | 26.3% | 10.3% | 1× | 4.30× | 4.43% |
| 512 | Third | 58.1% | 32.2% | 9.7% | 1× | 4.30× | 4.43% |
| 512 | Half | 68.6% | 24.1% | 7.3% | 1× | 4.30× | 4.43% |
| 1,024 | Turn | 17.4% | 17.4% | 65.3% | 18.5× | 1.00× | 1.00% |
| 1,024 | Group | 19.1% | 19.1% | 61.7% | 1× | 6.22× | 4.25% |
| 1,024 | Dialogue | 20.3% | 20.3% | 59.5% | 1× | 6.22× | 4.25% |
| 1,024 | Third | 33.3% | 18.0% | 48.7% | 1× | 8.30× | 4.25% |
| 1,024 | Half | 50.0% | 13.5% | 36.5% | 1× | 6.22× | 6.23% |

At 1,024, groups have between 2 and 37 replies. Group removes the
18.5-fold difference in total weight under Turn. Longer conversations
still get a larger share within a group. Very small groups can amplify
a single weak reply. In two groups only one follow-up fits. Third puts
two thirds of each such group's weight on one reply, 8.30 times what
that reply would receive under Turn.

To check concentration, we computed `1 / Σ pᵢ²`. It equals the number of
items when all weights are equal. At 1,024, moving from Turn to Group
raises the group measure from 568 to 722 and lowers the reply measure
from 8,985 to 6,369. Dialogue, Third and Half give reply measures of
6,135, 5,396 and 3,934. These measures describe the distribution of
weight. The number of independent problems stays fixed.

## Is more emphasis on openings helpful?

The [opening screen](DIALOGUE_FINDINGS.md#openings-and-a-possible-intervention)
flagged 445 general requests and 607 possible unsupported names across all
training conversations. Both can occur in one opening. The first two
percentage columns below show their weight out of **all eligible replies**.
The last two describe **only the 30 reviewed conversations**, normalized
separately to their combined weight. Each pair gives the two prior AI
readings. The general category there includes requests to explain or try
again at any depth. No examples were selected using these judgments.

| Rule at 1,024 | General openings | Possible name in opening | General requests in sample | Relationship questions in sample |
| --- | ---: | ---: | ---: | ---: |
| Turn | 5.0% | 6.8% | 20.0% / 18.8% | 10.0% / 11.9% |
| Group | 5.6% | 7.4% | 20.7% / 19.7% | 12.4% / 14.1% |
| Dialogue | 5.9% | 7.6% | 21.3% / 20.3% | 11.5% / 13.3% |
| Third | 9.8% | 12.8% | 32.5% / 31.7% | 10.4% / 11.9% |
| Half | 14.7% | 19.2% | 44.8% / 44.2% | 8.9% / 10.0% |

The primary evaluation scores the first response. That makes a high
opening share tempting. Comparing Dialogue with Half holds the group
and conversation totals fixed. Half would more than double the share
of broad requests in this small sample while reducing the share of
questions about relationships. A broad question can still uncover a
misconception. The automatic rules miss cases and the readings share a
model family. These diagnostics cannot establish tutoring quality.

## Before applying any weights

Keep Turn as the reference. Group is a simple candidate that aligns with
the problem-level evaluation and preserves later reasoning opportunities.
Keep the small 512-token resource pilot as planned. If 1,024 is feasible,
recompute the comparison with the frozen prompt. Reconsider the proposal
if only 512 fits. No policy has been applied to the model.

The calculations describe coefficients in a full pass at fixed parameters.
Training order, varying gradients and a finite update budget can change
what the model learns. A shuffled list alone cannot implement these weights.
For a uniform pass over `N` replies, multiply each teacher-only mean loss
by `N × pᵢ` before averaging. A microbatch of one must keep the multiplier.
Check this numerically with synthetic examples, including partial windows,
before using any new loss. Define the treatment of a final incomplete
window in the protocol. At eight replies per update, 8,985 leaves one.

## Local reproduction

The [batch check](../training/README.md#batch-verification), private
[dialogue readings](DIALOGUE_FINDINGS.md#local-reproduction) and locked
training split must be intact. This comparison is deterministic. Seed
314159 applies only to the earlier sample. No model or GPU is needed.

```sh
.venv/bin/python -m scripts.prepare_data --verify
.venv/bin/python -m scripts.audit_balance
.venv/bin/python -m unittest discover -s tests -q
```

The [audit](../scripts/audit_balance.py) rebuilds both ordered length
ledgers and verifies the training turn IDs, depths and earlier checksums.
It computes [exact weights](../training/balance.py) before joining the
flags and AI readings. The private report in
`results/phase4/balance-v1/summary.json` records coverage, per-depth
weights, concentration, both sets of observations, source hashes and
ordered weight digests. A changed rerun cannot overwrite it.
