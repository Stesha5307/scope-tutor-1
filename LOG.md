# Scope Tutor-1 research journal

Append dated entries in UTC. Keep failures, deviations and superseded decisions
visible. Store private outputs under `results/`.

## 2026-12-25 — Phase 1

### Inventory and setup

- The existing local Git repository was on an unborn `main` with no project
  history, tracked files, remote or research artifacts. The workspace contained
  only Git metadata. No other project was used.
- Inspected the Mac with `system_profiler`, `sw_vers`, `vm_stat`, `df` and
  Python. Found an M5 Pro, 15 CPU and 16 GPU cores, 24 GiB unified memory,
  macOS 26.6 and Xcode Python 3.9.6. The sandbox denied direct swap statistics
  and the additional permission request was declined. Swap remains unknown.
- Verified [MLX requirements](docs/ENVIRONMENT.md) and
  [source licenses](docs/SOURCES.md). Recorded Qwen/Qwen3-4B at `1cfa9a7`
  and eth-nlped/mathdial at `acc3878` as proposed inputs. The full upstream
  revisions are in [study.toml](configs/study.toml). No input files fetched.
- Initial package downloads failed inside the network sandbox. With permission,
  installed uv 0.14.0 into `.tools/`, managed arm64 Python 3.12.16 there and
  41 locked packages in `.venv/`. MLX and mlx-metal 0.33.0, mlx-lm 0.32.2,
  Transformers 5.27.1. System Python unchanged. See the
  [reproduction commands](README.md#reproduce-phase-1).

### GPU and model I/O

- Metal was invisible inside the sandbox. With device access,
  `.venv/bin/python scripts/check_gpu.py` passed at 00:11 UTC on Apple M5 Pro
  GPU 0. The synchronized product was `[[19,22],[43,50]]`. The availability
  estimate was 5,471,223,808 bytes, Metal recommended 19,069,665,280 bytes
  and free disk was 658,280,914,944 bytes. Recheck before any pilot.
- `.venv/bin/python -m scripts.smoke_test` passed on Metal with seed 17,
  two randomly initialized Qwen3 blocks, synthetic vocabulary, 4-bit affine
  groups of 64 and greedy decoding. The saved and reloaded fixture yielded
  eight tokens from eight prompt tokens and stopped at the limit. The sampled
  log probabilities were finite. The temporary directory was removed on exit.
  A missing Hub-style path failed before loading. No pretrained inference,
  4B fit measurement, training, timing benchmark or tutoring result.

### Decisions and verification

- Keep C−B primary. Share a single conversion and freeze prompt B before
  adaptation. The [paper](https://aclanthology.org/2023.findings-emnlp.372.pdf#page=7)
  reports overlap in the upstream test split. Plan 70/15/15 problem groups
  within upstream training only, seed 314159. No split was constructed.
- The installed MLX-LM loader reads test files beside training files.
  Physically isolate the test split. A final-message offset cannot ensure
  teacher-content-only loss. Added a synthetic reference mask and deferred
  real-tokenizer and gradient verification to Phase 4.
- `git fsck --full` reported a missing empty tree referenced by the initial
  workspace checkpoint. Restored the empty object with `git mktree` from
  empty input. Integrity check passed without changing any existing refs.
- Rebuilt a second temporary environment offline from `uv.lock` and cached
  packages. Both environments passed all nine offline unit tests.
  `uv pip check` passed. The default unittest discovery initially found no
  tests. Adding `tests/__init__.py` enabled discovery in both command forms.
- Phase 1 lock SHA-256 is
  `0e2fc8adbcbb75f4cecf11f9a0aee412349265fcd3a15b8be9f9ff0c04c485a2`.
  Draft settings SHA-256 is
  `959e045f2df4529122ba492850f5b5d1a585aed6d7f754ecb5d2eeaa76aaa2c9`.
- Phase 1 ends here. No external pushes, paid services, data downloads or
  production changes. Next work is the synthetic grouping and leakage test
  suite in [Phase 2](RESEARCH_PLAN.md).

## 2026-12-25 — Phase 2

### Before allocation, 00:27–00:33 UTC

- Started from clean local commit `48ae007` with the nine Phase 1 tests passing
  and empty artifact directories. Same Mac, Python 3.12.16 and unchanged
  dependency lock. Added only standard-library code.
- Set template trigram Jaccard thresholds at 0.65 for ambiguity and 0.80
  for merging before acquisition. Tested synthetic ID, text, dialogue,
  prefix, template, transitive and near-duplicate cases, injected split
  collisions, malformed turns and deterministic allocation. All 11 initial
  new tests passed.
- `.venv/bin/python -m scripts.fetch_mathdial` encountered sandbox DNS denial.
  With network permission, verified the [pinned source](docs/SOURCES.md),
  metadata license CC BY 4.0 and training blob. Downloaded only
  `eth-nlped/mathdial` training data at
  `acc3878459e0bd8c04ab840056572f0b8b1abe1f`, 7,181,555 bytes. SHA-256 is
  `d6135869c02dccf8d14756fa2f0367c5352922bb263ec22dc0eeace4da815d43`.
  Upstream test content was never requested.
- Automated schema checks on the unsplit source initially flagged 136
  nonstandard speaker records and 36 with empty turns. Counts alone showed
  simulated name labels alongside Teacher. Restricted alias mapping to a
  two-speaker conversation and exact first profile word with role checks.
  Combined adjacent same-speaker segments and stripped recognized act tags.
  Added regression cases before allocation. No manual dialogue review.
- Final exclusions were 36 rows with empty turns, three with unresolved
  speakers and one with an embedded role marker. These reasons can change
  across parser versions. Retired the mixed source after construction.

### Construction and verification, 00:33 UTC onward

- Ran `.venv/bin/python -m scripts.prepare_data` with seed 314159. Separate
  processes regenerated every file from the same input bytes and their SHA-256
  values matched. Rechecked disk bytes during staging. The full lock digest is
  `2f25241c0c95f0f34caf0faec26da536577e415d7af11c906261e6b7c6b3a305`.
  Settings file SHA-256 is
  `c7303960709f04cf2e85faa1a3ab685a51c02646327e12dafd6fbe5140c184ba`.
- Assigned 2,222 dialogues in 1,031 groups. Counts in groups/dialogues are
  722/1,561 training, 78/169 prompt development, 77/158 checkpoint selection
  and 154/334 held out. Reconciled all 2,262 rows including the 40 exclusions.
  No cross-split conflicts were detected. No distinct pattern pairs met the
  similarity thresholds. Semantic overlap outside these rules remains possible.
- Sealed at 00:33:31 UTC. Set the mixed source, holdout directory and its files
  to mode 000. Ran `.venv/bin/python -m scripts.prepare_data --verify` using
  metadata only. Verified checksum, row and group counts, role alternation
  and expected fields through the training reader only. No post-seal reads
  of validation or test content. The local access log covers project commands.
- `.venv/bin/python -m unittest discover -s tests -v` passed 28 tests including
  temporary end-to-end builds, tampering, locked paths, holdout denials,
  receipt checks and the Phase 1 tests. See [construction details](docs/DATA.md)
  and the [receipt](configs/mathdial.lock.json).
- Phase 2 complete. The maximum primary sample is 154 groups before eligibility
  screening. Assess precision on validation before the freeze. No model download,
  training or scoring. Phase 3 starts with a development-only input audit.
