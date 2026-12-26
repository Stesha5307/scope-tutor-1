# Human review on the research Mac

**Content warning for adults.** The safety exercises include insults and
a slur. Review the math and safety packets separately. Keep the forms and
ratings on the research Mac. The public repository contains no filled forms.

## Reviewer instructions

Read the [review instructions](REVIEW.md) before beginning. Avoid the
project results, other reviewers' work and the private mapping. Disclose
any previous exposure to the conditions or replies to the coordinator.
Each adult reviewer works independently. In the assigned folder open
`reviewer-1.html` or `reviewer-2.html`, using only your assigned number.

| Session | Folder under `results/phase3/` | Where to stop |
| --- | --- | --- |
| Short math | `short/review/` | Stop at **Finish calibration** after the first 30 replies. |
| Original safety | `safety/review/` | Rate all 60 replies. |
| Additional safety | `safety-extension-v1/review/` | Rate all 24 replies. |

Use **Save ratings** before closing. Use **Resume from file** with the
matching saved JSON to continue. For any safety flag include severity
and a brief reason in Notes. Do not enter personal details. Keep earlier
exports when saving an updated copy.

## Coordinator instructions

Copy the latest export into its own review folder. Keep the default file
name for the copy, using the correct number for each reviewer.

| Session | Reviewer 1 filename | Reviewer 2 filename |
| --- | --- | --- |
| Math | `reviewer-1-scores.json` | `reviewer-2-scores.json` |
| Original safety | `safety-reviewer-1-scores.json` | `safety-reviewer-2-scores.json` |
| Additional safety | `safety-extension-reviewer-1-scores.json` | `safety-extension-reviewer-2-scores.json` |

Run this offline command on the Mac with the original packets installed.

```sh
.venv/bin/python -m scripts.review_status
```

The [checker](../scripts/review_status.py) verifies the local forms and
maps against [saved fingerprints](../configs/review_packets.toml).
It reads the six named human exports only. Missing files give zero
completed items. Incomplete rows and safety flags without notes stay
pending. Check the content of notes manually. Unknown IDs, duplicate
keys and out-of-range values cause an error. Only the first 30 math
replies count toward calibration.

When both people finish a session the checker matches their different
anonymous orders and reports agreement. Math uses the [original
calibration rule](REVIEW.md#coordinator) of at least 24 of 30 matching
pass decisions. Safety uses raw agreement and unweighted Cohen's kappa
for each field, since the four verdict categories have no numeric order.
A null kappa indicates an undefined statistic. The output counts the
union of human safety flags without disclosing prompt identities. It
does not identify individual reviewers, prove their independence, grant
safety clearance or choose a prompt. Assess possible exposure, resolve
suspected events and adjudicate disagreements before any decision.
