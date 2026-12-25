# Working on Scope Tutor-1

- Work locally in this repository. Keep Polya, production data and integration
  code out. Do not push, publish, upload examples or enable remote tracking.
  Paid services require prior approval.
- Read `LOG.md`, `RESEARCH_PLAN.md` and `configs/study.toml` before changing a
  study decision. Check existing work first. Append dated UTC records of
  changes, commands, versions, outcomes, failed runs and unresolved limits.
- Use `.venv/bin/python`. Update `uv.lock` deliberately and record package changes.
  Follow the [verification commands](README.md#reproduce-phase-1). Never fetch
  a model as a fallback for a missing local path.
- Phase 1 is setup only. Do not start large downloads, training or expensive
  experiments under that authorization. Keep data, weights, checkpoints,
  caches, secrets, model outputs and environments out of Git. Check
  `git status --short --untracked-files=all` before any local commit.
- Check source licenses and record immutable revisions and checksums before use.
  The upstream MathDial test file stays outside this study. Split by problem
  group **before** expanding dialogues. Never optimize on the sealed holdout.
  It stays closed until the evaluation and checkpoint freeze is recorded.
- Score only the final teacher response content during training. Verify actual
  token spans, shift, padding and truncation against the real tokenizer and loss.
  Keep gold answers, labels and future text out of model inputs.
- Keep the A–D comparison paired. Record interventions and deviations. Report
  failure, harm, uncertainty and null results as carefully as improvements.
  Never interpret smoke tests as evidence of teaching quality.
