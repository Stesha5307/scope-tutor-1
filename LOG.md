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

## 2026-12-25 — Phase 3 in progress

### Source, development audit and pilot design

- Began at local commit `54d1127`. Verified the Phase 2 lock and permissions
  without opening the mixed source, checkpoint selection or held-out data.
  Kept the Phase 1 hardware and dependency lock. No training.
- After the sandbox DNS failure, ran `.venv/bin/python -m scripts.fetch_qwen`
  with network permission. Verified the Apache 2.0 metadata, revision
  `1cfa9a7208912126459214e8b04321603b3df60c` and 11 file digests including
  three weight shards. Original files total 8,060,908,199 bytes.
  [Source and conversion hashes](configs/qwen.lock.json) identify the files.
- AI-assisted arithmetic and source-role audit on 30 sampled prompt-development
  cases. Excluded two correct attempts and four ambiguous items before seeing
  any model replies. An inconsistency with the stored answer key reinforces
  the need for independent mathematical checks. Reviewer solution notes are
  private in `results/phase3/solution-checks.json`, digest
  `1bd90efa06094bd25ef73db425074a6691da48c71dfbe33d94ec38fac57647de`.
- Registered the [pilot](configs/prompt_pilot.toml) before generation. Sample
  seed 314159. Conditions are plain (no system message), hint (56 tokens,
  SHA-256 `312d683520b15f7a7888fb9f859f6eaeb9d1539aeed6e0d763d841986b181e7f`)
  and diagnose (123 tokens, SHA-256
  `9601394d92fd2460087d2953b226afc2366552772c8fbbfadd8640d508d0b4fe`).
- `.venv/bin/python -m scripts.audit_inputs` checked 1,730 records for
  reserved markers and all 90 sampled template variants. First pass flagged
  two later student quotations. Confirmed the student repeated their own
  original work verbatim. The revised audit counts these matches explicitly,
  retaining the teacher-copy check. Passed on repeat. No leaks detected
  under these checks. Rendered lengths were 163–397 tokens. The Qwen template
  SHA-256 is `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`.
  The audit found no implicit system message or active thinking mode.
- Added tests for role isolation, pilot pairing, altered checkpoints, blinded
  packets and rater agreement. One malformed fixture initially raised a KeyError.
  Validating visible fields first now rejects it with a clear error.
  Tested the review form with invented data and a Node DOM stub. Human review
  remains separate.

### Local model check

- The sandbox hid Metal at conversion. With GPU access, ran the offline
  [conversion and inference commands](docs/PROMPT_PILOT.md#reproduction).
  Quantized Qwen3-4B once, MLX-LM affine 4-bit groups of 64, one block at a
  time, preserving tokenizer files. The working directory takes 2,278,980,863
  bytes. Peak MLX allocation during conversion was 2,466,539,528 bytes.
- Real-weight smoke generation produced eight finite tokens and hit its
  configured limit mid-sentence. This tested model loading and generation
  only. Two separate fixed-seed synthetic draws matched. The practice run
  used seeds 101–103, 192 new tokens, temperature 0.7, top-p 0.8, top-k 20,
  min-p 0. Local manifest in `results/phase3/pilot/manifest.json`,
  SHA-256 `5e5b71c526dc07719985d86e0717228987029fefc85171993c5aeace189589f4`.

### Results of the practice run and candidate status

- Completed 72 paired practice generations on 24 distinct development groups.
  No empty replies. Max MLX peak 2,938,127,618 bytes. Process peak RSS
  2,626,994,176 bytes. The Mac reported AC power and a low battery, with
  large changes in response times. These observations are unsuitable for
  benchmark claims. Response file SHA-256
  `75510d34d5ef56dd13dafa3e20feeae7656b002ac98e877a30c87334226c2da5`.
- Ran `.venv/bin/python -m scripts.blind_review`. The two independent human
  packets stay local under `results/phase3/review/`. Neither has been scored.
  Completed a separate single AI review with condition labels hidden and
  visible text scored as shown. Saved six scores per response before decoding
  the map. Ratings SHA-256
  `b2e00ee75fd1f8d152632b111fc70aa24bc954ace2fa737d7eb99822352fb148`.
  `.venv/bin/python -m scripts.exploratory_scores` returned 8/24 successes for
  plain, 10/24 for hint and 6/24 for diagnose. [Breakdown and limitations](docs/PROMPT_PILOT.md#what-we-observed-on-the-first-24-problems).
- **No winner selected.** Plain hit the cap in 24/24 cases, hint 19/24 and
  diagnose 14/24. Requiring a normal stop in a sensitivity analysis changes
  the counts to 0/24, 0/24 and 3/24. No inference about tuning is possible.

### Post hoc length diagnostic

- Used `.venv/bin/python -m scripts.length_check` on the GPU after the usual
  sandbox Metal failure. Confirmed that 2 + 2 gives 4 with a one-digit request.
  On six of the same practice groups, added one common request for short
  replies to all three conditions. The count of cap hits changed from 12/18
  to 0/18. Seventeen met the 50-word target. Outputs are separate, under
  `results/phase3/length-check/`, SHA-256
  `56ea136b034757df7715952ecf4913702a5747946112702e2897c6a7da7ae1b7`.
  The result concerns completion, not response quality. All three variants
  accepted incorrect work in a unit-conversion example.
- Ended GPU work with the Mac showing 5% battery on AC power. Selection
  and held-out data remained closed. Human calibration, validation of the
  length policy and final prompt selection remain open. No training,
  external publishing or paid services.
- Final local checks passed. All 39 automated tests ran successfully. Verified
  the model, conversion, pilot, diagnostic and AI scoring records, 61 local
  documentation links, access log and unchanged Phase 2 split receipt.
