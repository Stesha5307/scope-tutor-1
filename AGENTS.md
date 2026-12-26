# Working on Scope Tutor-1

- Run research locally. Keep Polya, production data and integration code out.
  Treat every push as public. Share code, invented exercises, protocols and
  aggregate reports. Keep source dialogues and private journal entries local.
  Do not enable remote experiment tracking or use paid services without approval.
- Commit and push each verified milestone to the GitHub repository
  `Stesha5307/scope-tutor-1` on `origin/main`. Run relevant tests, stage
  intended files by name and inspect the staged diff and outgoing commits,
  including author and committer metadata.
  Keep datasets, weights, private reviews, individual outputs and secrets
  local. Push with `git push origin main` and verify the remote commit.
  Preserve history and reconcile divergence without force-pushing.
- Read `LOG.md`, `RESEARCH_PLAN.md` and `configs/study.toml` before changing a
  study decision. Check existing work first. Append dated UTC records of
  changes, commands, versions, outcomes, failed runs and unresolved limits.
- Use `.venv/bin/python`. Update `uv.lock` deliberately and record package changes.
  Follow the [verification commands](README.md#reproduce-phase-1). Never fetch
  a model as a fallback for a missing local path.
- Phase 3 has a verified local conversion under `models/qwen3-4b-mlx-4bit/`.
  Reuse it. Do not repeat downloads, start training or launch expensive runs
  under the pilot authorization. Keep data, weights, checkpoints,
  caches, secrets, model outputs and environments out of Git. Check
  `git status --short --untracked-files=all` before any local commit.
- Check source licenses and record immutable revisions and checksums before use.
  The upstream MathDial test file stays outside this study. Split by problem
  group **before** expanding dialogues. Never optimize on the sealed holdout.
  It stays closed until the evaluation and checkpoint freeze is recorded.
- Read [the data record](docs/DATA.md) before working with examples. Use
  `scripts.data_store.load_development` with the required stage only. Check the
  locks via `.venv/bin/python -m scripts.prepare_data --verify`. Leave both
  the mixed raw source and sealed data inaccessible. Never rebuild to inspect a split.
- Read [the practice record](docs/PROMPT_PILOT.md) and the
  [short-reply follow-up](docs/SHORT_STUDY.md) before more generation.
  Keep the 24 remaining practice groups in reserve until review. The safety
  packet contains generated insults and a slur. Warn reviewers first.
  Only a separate audit or grading process may call `load_prompt_references`.
  Keep anonymous packets, answers, reviews and the mapping local and out of Git.
- Read [the teacher-target checks](docs/TEACHER_TARGETS.md) before preparing
  training batches. The two audit prompts are provisional. Score only
  the final teacher response content during training. Verify actual
  token spans, shift, padding and truncation against the real tokenizer and loss.
  Keep gold answers, labels and future text out of model inputs.
- Keep the A–D comparison paired. Record interventions and deviations. Report
  failure, harm, uncertainty and null results as carefully as improvements.
  Never interpret smoke tests as evidence of teaching quality.
