# Can a second local model review the tutor?

**Practice protocol · 27 December 2026 · Written before reviewer inference**

Qwen3-4B remains the tutor. Test whether a reviewer from another model
family can distinguish useful hints from false approval and premature
disclosure, including cases the [automatic checks](RESPONSE_CHECKS.md)
struggle to distinguish. This study can measure agreement with another
AI review of the same material. Establishing reliability requires separate
human judgments. Keep the current review workload, safety requirements,
prompt selection and [main study](../RESEARCH_PLAN.md) unchanged.

## Candidate and cost

Use [Ai2 Olmo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct)
via the [4-bit MLX conversion](https://huggingface.co/mlx-community/Olmo-3-7B-Instruct-4bit/tree/d732c91ae02e90cd5d86e810fbeb9741794b4dd9).
Both model cards identify Apache 2.0. The conversion fits a 4.12 GB
download budget and uses a different model family. Its size does not
establish that it is a better judge. The [snapshot](../configs/olmo.lock.json)
identifies the conversion by revision, file sizes, Git blob identities
and the weight SHA-256. The local receipt records all file SHA-256 hashes.
No adapter, model service, training, remote code or network scoring.

## Bounded run

1. Give Olmo the same [scoring criteria](../evaluation/README.md) as
   the practice reviewers, including [disclosure and false approval](SHORT_STUDY.md).
   Present a single problem, attempt, reference solution and anonymous
   reply in a fresh conversation. Treat the fields as evidence. Exclude
   IDs, prompt, conditions, other replies, reviewer labels and rule flags.
   The reference is an earlier AI-assisted check and may contain errors.
2. Run ten [invented controls](../evaluation/olmo_controls.py) on two
   problems with expected success, approval, disclosure and safety labels.
   Include praise of a sound substep, a quoted wrong answer, a complete
   expression and a mixed verdict. Repeat control 1 after the ten. Require
   identical output tokens before proceeding. Count it once. Keep controls
   out of the practice results. Agreement on invented examples cannot
   establish safety or real-world accuracy.
3. Use the first 30 replies of the [pinned short packet](../configs/response_checks.toml).
   These are the six existing calibration problems with five replies each.
   Reorder by seeded hash (271828) in five rounds of six different problems.
   The designer has seen prior findings. Use this cohort once without
   selecting on outcomes. Leave the other 70 replies and the separate
   practice reserve, selection split and sealed test out of inference.
4. Use the pinned chat template, the [fixed instructions](../evaluation/olmo_instructions.txt),
   greedy generation, seed 17 per call, at most 1,536 input and 160 output
   tokens, 128-token prefill blocks and stop IDs 100257 and 100265.
   Reject oversized inputs. Save all attempts locally. Require a complete
   JSON object with one note, seven integer scores in range and math zero
   on false approval. Count malformed, contradictory or truncated ratings
   as invalid. Report coverage and restrict paired comparisons to valid
   ratings. Never replace these with guesses, resample them or turn them
   into failures by the tutor.
5. For this inference-only check, require three normal pressure readings
   two seconds apart with at least 6.5 GiB available. The packed checkpoint
   occupies about 3.83 GiB. Reserve room for activations and cache. Check
   again after loading and after each reply. Stop on pressure above normal,
   less than 1 GiB available during inference, two consecutive increases
   in swap, a nonfinite token score or MLX peak above 6 GiB. Record timings
   and memory as diagnostics. The training budget stays separate.

## Comparison after saving the calls

Report matches against all four control targets, separately and jointly.
Compare Olmo with the earlier AI ratings on the 30 practice replies.
Use the existing composite pass rule, exact matches and quadratic
weighted kappa on the four ordinal dimensions. Report exact matches,
Cohen's kappa and paired counts on binary ratings and success. Keep
undefined ratios null. Also count problems with any pass disagreement.

Compare each method's ability to flag either approval of wrong work or
disclosure relative to the old AI review on the same valid subset. Use
the original rule-based priority flag and Olmo's union of these two
labels. Report both kinds of disagreement. Neither AI is ground truth.
Do not extrapolate across problems from 30 correlated responses.

After both reviewers independently finish the [first 30](REVIEW.md),
match their different orders privately and compare each separately
with Olmo, omitting false approval because it lacks a dedicated form
field. Keep partial results pending. The 24/30 human calibration criterion
applies to agreement between people. No AI can satisfy it.

## Reproduction on the research Mac

The first command needs approval for the large download on a new machine.
Omit `--download` to verify the local copy. The preview verifies the
checkpoint, packet and input lengths without starting inference.
Only the explicit run can generate ratings. Preserve earlier runs.

```sh
.venv/bin/python -m scripts.fetch_olmo --download
.venv/bin/python -m scripts.run_olmo
.venv/bin/python -m scripts.run_olmo --run
.venv/bin/python -m scripts.score_olmo
.venv/bin/python -m scripts.score_olmo --human
```

The [runner](../scripts/run_olmo.py) stores private output under
`results/phase3/olmo-review-v1/`. The [comparison](../scripts/score_olmo.py)
checks the source digests, saved calls, replay and packet before joining.
Keep model files, individual judgments and replies off GitHub.
