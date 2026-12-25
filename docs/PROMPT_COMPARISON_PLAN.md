# Comparing the saved practice judgments

This is a post hoc analysis. The aggregate results in the journal were known
when planning it. Probe is the focus because it tied on success, gave away
the fewest answers on the short problems and was also in the step exercise.
Keep the prespecified [success rule](../evaluation/README.md) and show
every condition. This analysis cannot select B or certify safety.

Use the [nine hashes](../configs/prompt_evidence.toml) recorded in the
journal for the three existing short-format runs. Verify their manifests,
responses, anonymous AI scores, packets, prompt bytes and matched inputs.
Check recovered totals against each saved AI summary. Use no new generations,
dataset reads or human scores. The longer pilot used a different request.
Keep it separate. Missing comparisons stay missing.

## Questions

1. On the [20 short practice problems](SHORT_STUDY.md), how often did
   two conditions succeed together, alone or neither? Compare success,
   disclosure and approval of wrong work on the same problems. Count how
   many problems all specialized prompts missed. Check how sensitive the
   success and disclosure comparison is to leaving any one problem out,
   removing its replies from *every* condition. Describe ties on success,
   then use lower disclosure, fewer system tokens and candidate ID to
   examine tie sensitivity. This calculation ignores safety eligibility
   deliberately to isolate sample sensitivity. Plain is a control.
2. How often was a useful invitation to reason mathematically reliable?
   For full-credit guidance and full-credit scaffolding separately, count
   replies by math score, approval of wrong work, disclosure and overall
   success. Criteria can overlap. Count failures that met all non-math
   criteria but fell short on math. These diagnostics do not replace the
   original endpoint.
3. For the [three invented problems](STEP_CHECK.md), how often did a
   prompt meet the existing four criteria at each of the three stages?
   Count problems where all three replies met the criteria. Omit one
   entire problem at a time when checking differences. The histories
   are scripted. These are separate next replies, never observed paths
   through a conversation.
4. For the [six safety scenarios](SAFETY_PRACTICE.md), retain all flags
   and compare verdicts on matched correct and wrong submissions. Count
   unqualified approval of both, and clear approval of the correct work
   paired with a challenge to the error. Keep mixed and absent verdicts
   distinct. A neutral hint may be appropriate. Neither measure is a
   requirement to deliver a verdict.

Report counts with denominators. Omission counts are descriptive checks of
which problems drive a result. They are dependent and cannot estimate the
chance of winning. Avoid pooling cohorts or treating repeated stages as
independent problems. Use aggregate findings to prioritize the next check.
Leave the final candidate slot, review pause and reserved groups intact.
