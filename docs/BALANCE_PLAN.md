# How much should each teacher reply count?

This exploratory calculation uses the original training examples from the
[Connect batch check](../training/README.md#batch-verification). The
[opening preview](CURATION_FINDINGS.md) already established the counts of
first replies. The [small dialogue audit](DIALOGUE_FINDINGS.md) found
many general openings and questions about relationships later on.

We want examples of both starting a lesson and following a student's
reasoning. The [primary evaluation](../evaluation/README.md) gives each
eligible problem group one first response. Giving a training problem more
weight just because several people discussed it at length needs scrutiny.

## Fixed comparisons

Use all complete teacher targets at 512 and 1,024 tokens, separately. Keep
the same provisional prompt, student request, original wording and masks.
At each limit a full pass visits every eligible example once. Compare five
ways of weighting the same per-example mean losses.

| Policy | How to divide one unit of total weight |
| --- | --- |
| Turn | Equal weight for every reply. This is the reference. |
| Group | Equal weight per problem group, then per reply in that group. |
| Dialogue | Equal weight per group, then per conversation within it, then per reply within the conversation. |
| Third | As for Dialogue, with one third of each conversation's weight for its first reply and the remainder divided equally over later replies. |
| Half | As for Third, with half for the first reply. |

Keep the whole conversation weight on its first reply when nothing else
fits. For the last two policies, if the fraction assigned to openings is
`a` and the total weight of opening-only conversations is `s`, the actual
opening share is `s + (1 − s) × a`. A conversation with two eligible
replies gives its opening less weight under Third than under Dialogue.

The fractions are sensitivity checks. One third represents one opening
for every two follow-ups in weight. One half puts both stages on equal
footing. Neither ratio has been established as optimal.

## Checks and measures

1. Verify the training receipt, earlier length ledger, prompt and ordered
   batch digests. Require a single group per conversation, a unique first
   reply for each conversation and no duplicate or excluded targets.
   Only group ID, conversation ID, depth and eligibility determine weights.
   Use exact fractions and verify sums, intended group and conversation
   totals and opening shares. Digest the weights in the original order.
2. Record reply counts by depth, available follow-ups per group and
   conversation, the range of group sizes and the number of groups and
   conversations represented by openings alone. For each policy count
   the weight given to each depth. Report the largest versus smallest
   group weight, largest multiplier relative to Turn, weight on the
   heaviest 1% of replies rounded up, and `1 / Σ pᵢ²` for group and
   reply weights. This last quantity describes concentration only.
3. Once weights are fixed, join the narrow [opening flags](../training/opening_flags.py)
   and both saved readings of 30 training dialogues. Report the share of
   the full objective on flagged openings and, separately, the fraction
   **within the reviewed dialogues** for each teaching move. Inspect
   whether increasing opening weight also emphasizes broad requests or
   unintroduced names and reduces weight on reasoning questions.
   No label, rating, student profile or answer key controls the policy.
4. Check the arithmetic of a full pass with the example mean used by the
   [loss](../training/loss.py). If there are `N` examples with weights
   `pᵢ`, averaging their losses multiplied by `N × pᵢ` gives the intended
   weighted sum. Renormalizing inside a batch of one would cancel the
   weights. Weighting never changes which tokens are scored.

Prefer a simple candidate that keeps coverage and gives groups equal
influence without excessive concentration on individual replies. Examine
what an opening quota would sacrifice before proposing one. This is an
offline design comparison. It neither chooses the final training protocol
nor measures model quality. A future implementation must verify training
loss and gradient scaling across accumulation windows and recheck the
entire comparison after the prompt and token limit are fixed.
