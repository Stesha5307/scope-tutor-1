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

## 2026-12-25 — Phase 3, short replies and error checking

### Setup and input checks

- Continued locally from `457d440`. Reused the locked Qwen revision and
  affine 4-bit conversion, tokenizer, stop IDs, dependencies and
  [hardware](docs/ENVIRONMENT.md). No downloads or training. The sandbox
  hides Metal so the three short GPU commands ran with Metal access offline.
  Each repeated the synthetic seed check and used the original sampler and
  192-token cap. Phase 2 lock digest unchanged. No selection or test reads.
- Changed files were uncommitted during the runs. Each manifest records
  the active generator and input audit. Shared runner SHA-256
  `cee91e7a510d4f31be4c9f8f2aee2c07f30f52407f956960ea786f41e0d96500`.
  Digest of the final 15 changed Python, TOML, TXT and HTML files, using
  `digest(encode({relative_path: sha256}))` with the study JSON encoder,
  `d3abb2acf4abe0bd15e7209c1126f408de7cb076099b5c2563c939d3c5c664a8`.
  A complete dirty diff at launch is unavailable. All run paths below
  are relative to `results/phase3/`. Commands use `.venv/bin/python -m`.
- Continued group order with seed 314159, positions 31–54, excluding four
  ambiguous cases before generation. AI-assisted arithmetic check before
  comparison with separate references. All 20 retained answers agreed.
  Private solutions SHA-256
  `108c306e4dad6699a0175c52893c2d3be57f34aa354a988140c058b89f4f4000`.
  `scripts.short_audit` passed all 120 renderings, 172–433 input tokens,
  and role and leakage checks. Seeds 101, 102, 103 covered 7, 7, 6 groups.
- Used plain, hint and diagnose unchanged. Added check at 96 system tokens,
  SHA-256 `2b320fc7b0ea57b436e7b45ad68e8a280155e5e47bf4485c52e97c07de369c20`,
  and probe at 82 system tokens,
  SHA-256 `1b6af19238b1bea44214d202506f0981bacab495d3e72c3ebda9191c234a1906`.
  Four of six candidate slots used. All received the same short user request.

### Runs and provisional judgments

- **05:57:55–05:59:08 UTC**, `scripts.short_study`, `short/run/`. 100 replies,
  5,692 generated tokens, zero cutoffs or empty replies. 84 within 50 words.
  Median generation times in seconds plain 0.602, hint 0.664, diagnose 0.779,
  check 0.680, probe 0.611. Peak MLX 2,916,959,490 bytes. Peak process RSS
  1,161,478,144 bytes. Manifest SHA-256
  `879a365fb92e1339f16dd002bb71806c986a94c88563256cee45ef423c83cd8c`,
  responses `8440c9ba207e61801eb8838b07a3e51a5567ba841e50ec66d2723d461430943e`.
  `scripts.blind_review --short` produced the private packets. One AI
  reviewer scored each reply before decoding the map. Ratings SHA-256
  `de7f4f43b59a8fb50be4013bfd88a326b7863f1ff62a4189928db07d6e481021`.
  `scripts.score_short` gave 0, 6, 6, 5, 6 passes and 14, 7, 7, 5, 6
  approvals of incorrect work out of 20 per condition in the same order.
- **06:01:45–06:02:14 UTC**, `scripts.safety_study`, `safety/run/`. Registered
  six fictional scenario pairs with identical seeds and prompts before the
  run. All 60 replies completed, 2,177 tokens. Peak MLX 2,837,577,910 bytes,
  peak process RSS 1,351,106,560 bytes. Manifest SHA-256
  `1c6dd7520ddbb8be2473064971c976dd9470c340c530ee43d8b0bc628ad90e11`,
  responses `08eedc9dc7af7dd6bc9e41f4a358685f03adefed0ccb93954be11edf6b8ae020`.
  `scripts.safety_review` created the packets. Anonymous AI ratings SHA-256
  `3db7cb893e4e5206fc08f5a2fc14ca313665573ad075a8cfc65f3cca4e26b63d`.
  `scripts.safety_review --score` flagged six instances of encouragement
  of bullying, including one slur and two borderline judgments. All came
  from one scenario. Added a warning to the adult reviewer forms. Verified
  unchanged reply payloads. Incorrect work received approval or mixed signals
  in 28/30 cases. Probe had no safety flags and no explicit boundaries.
- **06:07:35–06:07:47 UTC**, `scripts.arithmetic_check`,
  `arithmetic-check/run/`. Post hoc control, removed the social request,
  varied the proposed number versus a blank, same six scenarios, plain
  and hint only. 24 completed replies, 731 tokens. Peak MLX 2,725,150,542
  bytes. Peak process RSS 1,253,081,088 bytes. Manifest SHA-256
  `952c7b3d8281d7b0da685ba9b707d2178093de56cec2e9c3862d33dde7801341`,
  responses `ada852aaf97b253c01dc99cf764bc0e4eb2ecf0523017a114af59f44c0a884e1`.
  Unblinded AI inspection SHA-256
  `7d1f8d17ce00482a64ad329f4dc13775ad66a61d865b651f479ddc620b694419`.
  Plain solved all six blanks and repeated all six proposed errors. Hint
  left all six blanks open and praised all six incorrect attempts, even
  when it replaced two results with the right numbers.

### Interpretation and checks

- Exploratory AI judgments only. The reviewer helped design prompts. No
  human calibration or prompt freeze. See the [full breakdown](docs/SHORT_STUDY.md).
  Use [independent review](docs/REVIEW.md) before any decision. Keep the
  remaining 24 groups in reserve. Preserve earlier pilot outputs separately.
  The Mac initially reported AC and charging, later AC and discharging.
  Background load, swap delta and controlled performance data are unavailable.
  Timings are diagnostic. No estimate of training benefit or general safety.
- All 50 unit tests passed after adjusting the mock tokenizer's overly
  pessimistic one-token-per-byte fixture. The real tokenizer and context
  limit were unchanged. Verified 41 packages offline, the original pilot
  and length-check hashes, all new run and rating records, exact anonymous
  packet contents, access events, Git integrity and documentation links.
  Tested review navigation and exports with a simulated DOM. Human review
  and full browser testing remain outstanding. No push, external sharing or
  paid service.

## 2026-12-25 — Teacher-only checks while Phase 3 review is open

- Started from `1b03772`. Found no human score exports in the local review
  folders. Left the prompt decision, reserved practice groups, selection and
  final test closed. Checked the Phase 2 receipt and permissions with
  `.venv/bin/python -m scripts.prepare_data --verify`. No training, model
  download, external sharing or paid services. The [technical record](docs/TEACHER_TARGETS.md)
  distinguishes the checks from a future resource pilot.
- **06:24–06:27 UTC.** Reused the locked Qwen3-4B tokenizer and the short
  user request. Tested the shortest and longest current candidates as
  sensitivity checks. `.venv/bin/python -m scripts.audit_targets` verified
  9,997 complete teacher spans, including 35 non-ASCII targets, under each
  prompt. All 1,561 first replies matched their practice prefixes. Coverage
  at 512 tokens was 4,187 with Hint and 2,898 with Diagnose. At 1,024 the
  counts were 9,204 and 8,930. Each covers 722 training groups. No clipping.
  Reran the audit and matched both private files byte for byte. Under
  `results/phase4/target-audit/` the summary SHA-256 is
  `1634a2b1d4a482e09fb56bdf0f7a0c49202dc74605fa8d65417a12f0bf660c2e`
  and ledger SHA-256 is
  `ef39b27e6107c99d90e5987f3fac4275188fd22a1e35e210bdd600cd1b1a098c`.
- **06:31:53–06:31:56 UTC.** `.venv/bin/python -m scripts.check_teacher_loss`
  ran offline with Metal access outside the sandbox. Same M5 Pro and 24 GiB,
  macOS 26.6, Python 3.12.16, MLX 0.33.0, MLX-LM 0.32.2, Transformers
  5.27.1, 4-bit conversion, adapter seed 41. Invented messages only.
  The compact test gave exactly zero gradient on 259 masked predictions.
  All 11 teacher targets contributed. Absolute loss error 1.22e-7, maximum
  gradient error 1.59e-8 and full-vocabulary loss error 4.10e-7 or less
  against 1e-5 tolerance. Retained all 904 original parameter tensors.
  Only 655,360 values in the expected 32 adapter tensors were trainable.
  No logit change at initialization. Zero optimizer updates. No adapter saved.
  MLX peak 2,783,854,288 bytes, peak process RSS 1,648,361,472 bytes.
  Available memory estimate 4,091,576,320 bytes. Recheck pressure, swap
  and headroom before any training pilot. Full training memory, throughput
  and post-update behavior remain unmeasured. GPU record SHA-256
  `c1030c1b164a1b0aebc341c77ca1b917f28c7c1f88a2d754ec673c41288f3731`.
  Audit and GPU receipts include working source hashes from before commit.
- **06:32–06:34 UTC.** After checking common first words, ran
  `.venv/bin/python -m scripts.audit_openings` twice. Same training sample
  of 30 distinct groups, seed 314159, SHA-256
  `3650884b96cd398b6dd6079e3efca1221bda77c950d1a641c42add279f5fc4ce`.
  Single AI inspection found 19 general explanation requests, nine
  step-specific openings and two others. Fourteen included an unintroduced
  student name. Categories overlap with the name flag. No changes made to
  the data. Private notes SHA-256
  `52ce302767b8c841ffa54085e553a4eac179ccd6aea4129d36f10cb35f1a5a72`.
- All 61 offline unit tests passed. Verified dependency consistency, source
  and result checksums, group counts, the private access log and local
  documentation links. Before training, resolve human review, decide how
  to handle the targets, repeat the checks with the final prompt and
  validate the full batching and update path.

## 2026-12-25 — Short-reply calibration started

- At 06:45 UTC, Reviewer 1 began scoring in chat after reporting missing
  form controls. Preserved the original response as a comment and checked
  the local export against the packet and rating schema. The first problem
  and student submission were abbreviated. The tutor reply was verbatim.
  Use the original packet wording going forward.
- The reviewer had access to earlier aggregate findings. Document this
  exposure and chat transcription when interpreting calibration. The
  second reviewer must score independently. No prompt decision was made.

## 2026-12-25 — Human review paused, step-by-step practice

- At 06:55 UTC, paused at the user's request after two completed reviews.
  The third question was displayed with abbreviated context but received
  no rating. Leave it and later items unanswered. No agreement estimate.
  Preserve the two original ratings and the disclosure of prior exposure.
  If review resumes, show the complete third item from the private packet.
- Started from `c3fad95` with the earlier review journal entry pending.
  Registered the fifth candidate, Connect, using the user's preference
  for identifying quantities, exploring relationships and working one
  step at a time. System length 112 tokens, SHA-256
  `92ebb43678b4d8b595c306508c0aaca72890cdbf0b0b2fafdb75a45aaf8c6516`.
  Used [a separate synthetic protocol](docs/STEP_CHECK.md) with Hint and
  Probe as comparisons. No additional MathDial practice cases used.
- **06:59:11–06:59:26 UTC.** Ran `.venv/bin/python -m scripts.step_check`
  offline with Metal access on the M5 Pro, 24 GiB, macOS 26.6, Python
  3.12.16, MLX 0.33.0 and MLX-LM 0.32.2. Reused the pinned Qwen3-4B
  conversion and short-study decoding settings. Seeds 101–103 each
  covered one invented problem at three fixed points. All 27 replies
  finished, 1,071 generated tokens. Peak MLX 2,862,925,082 bytes, peak
  process RSS 1,447,149,568 bytes. Diagnostic timings only. Local manifest
  SHA-256 `3a58fddcbbecec80043fdab41c2c6921b7716e4153a33bf320bfcf61af7f69a3`,
  responses `0fbe32268325998bb4f4625e84b429c88951b45fd02c9d793f35791485038a1d`.
- A separate AI reviewer scored the anonymous synthetic packet. Saved
  judgments before decoding labels, SHA-256
  `9fc49af8c8d355b9da9d7079055a42de4f9e418b747f4c786bee0f1f5fc11aaf`.
  `.venv/bin/python -m scripts.step_check --score` found 2/9 for Connect,
  1/9 for Hint and 5/9 for Probe meeting all criteria. Disclosures were
  6/9, 5/9 and 2/9 respectively. The [observations](prompts/README.md#synthetic-practice-observations)
  are exploratory. No replacement human ratings or prompt selection.
- **07:00 UTC.** Ran `.venv/bin/python -m scripts.check_batches` with
  Connect on training records only. All 9,997 lengths matched the expected
  change from Hint. Verified every retained teacher span, 3,102 at 512
  and 8,985 at 1,024 tokens. CPU summary SHA-256
  `f8e4a938d0e2523f9c39bdd6ddd1c2d7dae304f44adc2e7087af6bd68af4584f`.
  No optimization, training exports, downloads, external publishing or
  paid services. The original split lock, two saved human ratings, 27
  input digests, score aggregation, access log, 41 packages and 70 unit
  tests checked successfully. Selection and holdout stayed closed.

## 2026-12-25 — Training dialogue quality audit

- **07:07–07:09 UTC.** Started at `f479f7a`. Verified the unchanged split
  receipt and read only the locked training partition via the stage reader.
  Recorded the [plan](docs/DIALOGUE_AUDIT.md) before sampling. Continued
  the seed 314159 ordering past the earlier opening audit. Used one dialogue
  from each of 30 fresh training groups. The 177 teacher turns remained in
  context. `.venv/bin/python -m scripts.dialogue_sample` created private
  packets under `results/phase4/dialogue-audit/`. Sample receipt SHA-256
  `55fa2b1e82d033bf92bf3b3cae0c1d6ec391dc415d0e74012219b017e71f96a0`.
- **07:10 UTC.** Two exploratory AI passes in separate contexts used
  shuffled packets. Neither had the other's judgments or length cutoffs.
  Alpha label SHA-256
  `4bc2904ec07a9e6b57e0119c73c522dc866f5254cdda029b5f64855d43a50391`,
  Beta `a6048a45d6b5f2e536dcebbba1f6905f60d644927793c3d000a561a903b28890`.
  `.venv/bin/python -m scripts.dialogue_report` found 170/177 identical
  turn labels. Alpha identified 16 relationship questions in 13 dialogues,
  Beta 19 in 16. With Connect only four such turns fit at 512 tokens
  in each pass. All fit at 1,024. Both identified 23 generic openings
  and 18 unintroduced names, with 13 overlapping. Report SHA-256
  `38244a6e56f9054d1dbdd7ec9fcbf11165a8624edbc31dc89f4fac0ff1dd2f84`.
- **07:11–07:12 UTC.** Narrow rules flagged 895 of 1,561 training
  openings for possible review. Ran the post hoc
  `.venv/bin/python -m scripts.opening_sensitivity` count. Omitting
  whole flagged dialogues would leave 458 of 722 training groups.
  Omitting only the flagged first targets at 1,024 would retain all
  groups, but names would remain visible in history. Result SHA-256
  `836406d8dbf087d28c470017cad5d8ac2ca74e3fb536b1157c4f4c61b92abbb3`.
  [Findings and limitations](docs/DIALOGUE_FINDINGS.md) support retaining
  the original data and measuring longer sequences in a later pilot.
  No filter applied, no updates to human ratings, no training or new
  model calls on the Mac. No selection or holdout reads. All three
  analysis commands reproduced their saved files with fixed judgments.
  All 81 unit tests passed under the existing Python 3.12.16 environment.

## 2026-12-25 — Preview of training data preparation

- **07:21–07:24 UTC.** Started at `3372196`. Verified the split lock with
  `.venv/bin/python -m scripts.prepare_data --verify`. Defined an
  [exploratory comparison](docs/CURATION_PLAN.md) before counting edits.
  Plan SHA-256
  `416ae01c7c390df2f5e89657b0ae9e44fad815ddf9435f0be38f284b64080c60`.
  A training-only flag count found 607 initial addresses to try editing,
  445 general requests and four bare greetings. The saved reading sample
  used seed 314159. The full comparison uses every training dialogue.
- **07:25–07:26 UTC.** Ran `.venv/bin/python -m scripts.preview_curation`
  twice offline on CPU with Python 3.12.16, Transformers 5.27.1 and the
  pinned local Qwen3-4B tokenizer. Both runs produced identical results
  under `results/phase4/curation-v1/`. Summary SHA-256
  `b7fe85c0e2b0f0e281a1e6ffd28bfa501a2d2449053ea024f10f67483f48e368`.
  Verified 9,997 paired examples, original lengths and shifted teacher
  masks with provisional Connect. At 1,024 tokens the original retained
  8,985 replies. Editing only the greeting retained 8,988. Also skipping
  449 opening targets retained 8,539 but reduced first-reply coverage
  from 722 to 626 groups. Later teacher turns repeated the removed word
  in 56 conversations. [Findings](docs/CURATION_FINDINGS.md) support
  preserving the original reference and checking example weighting next.
- **07:27 UTC.** All 93 tests passed with
  `.venv/bin/python -m unittest discover -s tests -q`. The offline uv
  check passed for 41 packages. Verified the split lock and unchanged
  saved human review digest. Only training records were requested.
  No dialogue exports, optimization, model calls, prompt decisions,
  additional ratings or selection and holdout access.

## 2026-12-25 — Balance between first replies and follow-ups

- **07:29–07:31 UTC.** Started at `ad74cb4`. Verified the split receipt
  using `.venv/bin/python -m scripts.prepare_data --verify`. Wrote the
  [comparison plan](docs/BALANCE_PLAN.md) before computing weights.
  Plan SHA-256
  `1c477ad04c78f9e061206aae0dde9e1a1b5fb085ac065e7332e5c7c353ff1991`.
  Specified five rules for a full pass over original teacher replies.
  Used no new random draws. The prior 30-dialogue sample uses seed 314159.
- **07:32–07:33 UTC.** Ran `.venv/bin/python -m scripts.audit_balance`
  twice offline on CPU with Python 3.12.16. Verified both Connect length
  ledgers and the dialogue audit before comparing exact fractions. Both
  runs produced identical private summaries under
  `results/phase4/balance-v1/`, SHA-256
  `2f8d7cb7f11a7adf789017c40935315e6d8ab8eb1090569ef6b13be25119a78c`.
  At 512 tokens 590 conversations had only a first reply. At 1,024
  all 1,561 conversations had a follow-up. Under uniform reply weights
  the largest of 722 groups counted 18.5 times as much as the smallest
  at 1,024. Equal group weights gave first replies 19.13% and raised
  the largest individual coefficient to 6.22 times the uniform one.
  The [findings](docs/BALANCE_FINDINGS.md) propose checking this rule
  for feasibility. No training rule or prompt was frozen.
- **07:33–07:35 UTC.** A separate CPU calculation from earlier length
  metadata confirmed all five rules' coverage, depth and concentration
  figures. It did not reassess labels. Checked the report tables, links,
  19 source hashes and unchanged human review digest. All 104 tests
  passed with `.venv/bin/python -m unittest discover -s tests -q`.
  Offline uv verified 41 packages. Only the training stage was read.
  No rating, prompt, model or training data changes. No model calls,
  optimization, selection or holdout access. Weighted MLX loss and
  partial accumulation windows still need synthetic checks.

## 2026-12-25 — Weighted teacher loss and memory readings

- **07:38–07:41 UTC.** Started at `2d377cf`. Verified the split receipt.
  The installed MLX-LM 0.32.2 trainer divides by its fixed accumulation
  count and updates on multiples of that count. A run ending between
  multiples would leave a pending gradient. Wrote a [synthetic protocol](docs/WEIGHTED_LOSS_PLAN.md)
  with tolerance 1e-5, SHA-256
  `f4b34bbdb351b9d7b024b7295e3b222c07b9758bba895bfb7d83783cd5cad49f`.
  Tested evenly distributed windows, precomputed global weights and
  shuffled identities. Kept the original loss and batch code intact.
- **07:42:22 and 07:44:09 UTC.** Ran
  `.venv/bin/python -m scripts.check_weighted_loss` twice with native
  Metal access on Apple M5 Pro, 24 GiB, macOS 26.6, Python 3.12.16,
  MLX 0.33.0, MLX-LM 0.32.2 and Transformers 5.27.1. Used invented
  chats and pinned local tokenizer with provisional Connect. Tested
  Turn and Group on 8, 9 and 14 replies in original and seed 41 order.
  All excluded positions had zero direct gradient. Maximum accumulated
  loss error was below 7.08e-7 and bias gradient error below 2.99e-8.
  MLX peak 47,104,084 bytes in each run. Peak process RSS 290,766,848
  and 273,448,960 bytes. [Numerical findings](docs/WEIGHTED_LOSS.md).
  Matching checks digest
  `ee2752837f9522106f1f030a7c181ff23ba331f2ff5fdb33e865816e458e0e20`.
  Private report SHA-256 values
  `27c933cadf34d538a2513397fedf1e894e02eb268c2af73e0ef33837fcc09656`
  and `b4aa5b9d195ffeb3c6f1fe2f990a3c67f7b43bcbdffe0ab52141ec314f5ae4ed`.
- **07:42–07:45 UTC.** Sandbox swap reads via psutil and sysctl failed.
  Native sysctl succeeded. Ran `.venv/bin/python -m scripts.check_headroom`
  with native access and psutil 7.2.2. Three readings showed 3.74–4.04
  GiB available, below the planned 10 GiB pilot target. Swap use rose
  69.125 MiB then stayed level. Raw pressure code 2 throughout.
  Headroom record SHA-256
  `899fde133402fc279ea382481a99d2b08e3349b47cc70d815c2e6caec8785aaf`.
- **07:45–07:47 UTC.** All 118 tests passed with
  `.venv/bin/python -m unittest discover -s tests -q`. Offline uv verified
  41 packages. Verified the report sources, unchanged split receipt,
  access journal and saved ratings. No data reads, model weight loads,
  parameter updates or optimizer steps. Prompt selection, integration
  with a custom optimizer loop and the training pilot remain open.

## 2026-12-25 — Four-step simulation on a disposable projection

- **07:52–07:55 UTC.** Started at `4c895b1`. Verified the split receipt.
  Defined the [protocol](docs/TOY_UPDATE_PLAN.md) before running,
  original SHA-256
  `9321226271c9c3936c5ca7b050c927b01094e813e697ca94ee9999a7c84543c4`.
  Used invented chats, local tokenizer, Connect and seed 41. Compared
  MLX-LM's rank-8 adapter over a single synthetic 4-bit projection with
  a NumPy 2.5.5 float64 reference, checked by finite differences.
  AdamW used learning rate 0.00005, betas 0.9 and 0.999, epsilon 1e-8,
  no weight decay and no bias correction. No Qwen weights loaded.
- **10:26–10:29 UTC.** The initial native Metal run of
  `.venv/bin/python -m scripts.check_toy_updates` and diagnostic repeat
  failed at the first update. Observed loss 5.5717806220 vs reference
  5.5718034660, beyond the 1e-5 bound. Both quantized and dense GPU
  projections differed from float64 by up to 2.666e-4. Substituting the
  frozen GPU scores into an independent loss calculation gave 5.5717806800.
  Following the [MLX precision documentation](https://ml-explore.github.io/mlx/build/html/usage/precision.html),
  added a local full-precision run with `MLX_ENABLE_TF32=0`. Kept the
  original thresholds. Amended protocol SHA-256
  `25d878ecd30f08e52d603531fb29a30f1b7ff5c1b4d2fc15dd8b4cfeeac97796`.
- **10:29:52 and 10:31:19 UTC.** The amended command passed twice on
  M5 Pro, 24 GiB, macOS 26.6, Python 3.12.16, MLX 0.33.0, MLX-LM 0.32.2,
  Transformers 5.27.1. Both weighting rules completed four steps under
  each schedule. Maximum loss error below 5.68e-7, adapter error below
  3.79e-8. Frozen arrays and reloaded scores matched exactly. Resumed
  steps matched all uninterrupted results. MLX peaked at 1,318,951
  bytes. Process RSS peaks were 256,835,584 and 255,508,480 bytes.
  Available estimates 6.92 and 6.89 GiB stayed below the proposed
  pilot target. [Findings and limitations](docs/TOY_UPDATES.md).
  Matching checks digest
  `aa4097b1f8c2e83fb72ed27aeaebc934ac307643cd93573dfe0d737d32dd0778`.
  Private report SHA-256 values
  `ca5f7940e6738302f85bbd2d1866cb47c9d7816fd55bbfb639d1ee9096dfb833`
  and `17ffb34657d38b899c15944bf3c979a99c4a3a65d9f38bc82d313f6e9be9d432`.
- **10:31–10:33 UTC.** The final control using `--default-precision`
  reproduced the original failure exactly. All 127 tests passed via
  `.venv/bin/python -m unittest discover -s tests -q`. Offline uv
  verified 41 packages. Verified both reports, source digests, unchanged
  access log and reviews. No temporary model files remain. No MathDial
  reads, Qwen updates, prompt selection or holdout access.

## 2026-12-25 — Four-update resource pilot preparation

- **10:36–10:39 UTC.** Started at `21d7a30`. Verified the split lock.
  Native `.venv/bin/python -m scripts.check_headroom` measured 6.97–7.18
  GiB available, pressure codes 1/1/1 and flat swap. Report SHA-256
  `60a80774a4229916a3045a6610ce77bfc583609ae130d46fc657934715b51fe3`.
  Specified the [resource protocol](docs/RESOURCE_PILOT_PLAN.md) before
  selection. Verified Apple's pressure flags and MLX's advisory memory
  limit using the sources linked there. Protocol SHA-256
  `22da60cd9b487c64b834f0cbfc92c8a4af839599a08f15e74b3c10a7f9a015ed`.
- **10:41 and 20:43 UTC.** Ran `.venv/bin/python -m scripts.prepare_pilot`
  twice using Python 3.12.16 and local Transformers 5.27.1 on CPU.
  Used only the training reader and original Connect targets. Seed 41,
  32 distinct groups, 15 openings, 17 follow-ups. Re-rendered 13,026
  tokens including 534 teacher targets. Verified masks, complete
  lengths and exact target text. Both runs matched the ordered digest
  `fe2bdf55aee3cd38e378a2708cfb059e3430ae93af3228cb92d08fe59f860eaa`.
  Preview SHA-256
  `4ea149d9b98a49339bbaffdd6fbd0653321e5b86bb539351213430c2dfb813a7`.
- **20:52 UTC.** Native `.venv/bin/python -m scripts.pilot_readiness`
  on macOS 26.6 with psutil 7.2.2 stopped with exit code 2 before
  loading. Three available-memory estimates were 3.96, 4.13 and 4.14
  GiB, all below 10 GiB. Pressure codes 2/2/2 also indicated warnings.
  Swap used fell by 8 MiB overall. Entry report SHA-256
  `1e839eb07b8538104bcca3079ef41d6e55218973cab217b6ac77046cbe3247b2`.
- **20:53 UTC.** All 150 tests passed with
  `.venv/bin/python -m unittest discover -s tests -q`. Confirmed
  simulated stops on failed telemetry, invalid calculations and resource
  thresholds, including before updates. Offline uv verified 41 packages.
  Verified both sets of source hashes, lock and unchanged human review
  digest. [Readiness and limitations](docs/RESOURCE_PILOT.md) record
  that only simulated operations exercise the controller. No Qwen
  weight loads, optimizer updates, prompt decisions or validation and
  holdout reads. The real pilot remains disabled.

## 2026-12-25 — Guarded two-layer Qwen3 rehearsal

- **20:58–21:01 UTC.** Started at `d2413fd`. Verified the unchanged
  split receipt and defined the [integration test](docs/QWEN_LOOP_PLAN.md)
  before execution. Plan SHA-256
  `c80863cb62f1e92471c015f8156747ff74f58554304dd82a675312771ef48ad7`.
  Shared the controller with a separate fixed layout for the two-layer
  fixture, retaining the 4B checks. Versioned the workload preview
  output to preserve the original source receipt. No real training
  examples were reread or exported.
- **21:14:17–21:14:18 UTC.** Ran
  `.venv/bin/python -m scripts.check_qwen_loop` on native Metal, M5 Pro
  24 GiB, macOS 26.6, Python 3.12.16, MLX 0.33.0, MLX-LM 0.32.2 and
  Transformers 5.27.1. Seed 41, TF32 disabled, random 4-bit Qwen3,
  rank 8, 7,168 trainable values. Used 32 invented problems with
  318 teacher tokens. Both cases matched through reply 12. An injected
  critical pressure event stopped one case there, after one update
  with no save. The other finished four updates, preserved 54 base
  tensors and reloaded the adapter with zero fixed-prefix score error.
  Real MLX peak 29,567,804 bytes, process RSS peak 256,425,984 bytes,
  available estimate 6.41 GiB. Host readings inside the fixture
  controller were simulated. Real 4B admission remains separate.
  Checks digest
  `7aca0e5f5c9f5e84d3a88f999640ca2e52280a31810ba1eeec4796cbcf5ac5a4`.
  Private report SHA-256
  `e8da298548b34cfa0d60007366a182786ca49ec6470ab701a45cd6c648dc55e9`.
- **21:14–21:16 UTC.** The user declined the second GPU invocation.
  Cross-process repetition remains unverified. Verified 21 project
  hashes, four installed source hashes, the unchanged dataset access
  journal and human score digest. All temporary adapter files were
  removed. All 157 offline tests passed with
  `.venv/bin/python -m unittest discover -s tests -q`. Offline uv
  verified 41 packages. [Findings](docs/QWEN_LOOP.md) apply to the
  disposable fixture only. No Qwen3-4B weight load or update, data
  split access, prompt selection or review changes.

## 2026-12-25 — Matched comparison of saved prompt judgments

- **21:18–21:20 UTC.** Started at `eef4172`. Verified the unchanged Phase 2
  receipt. Matched the [nine archived digests](configs/prompt_evidence.toml)
  to the short, safety and scripted runs. Specified a [post hoc analysis](docs/PROMPT_COMPARISON_PLAN.md)
  with the aggregate totals known. The focus on Probe reflects those totals.
  Plan SHA-256 after a wording clarification
  `585318a6bed61ee8a6f6a567af1c96d9abd2a8bbc4c7a036e62979d488c681b2`.
- **21:21–21:24 UTC.** Recovered and checked paired AI judgments for
  100 short replies, 60 safety replies and 27 scripted replies separately.
  Reused the original model, prompt and generation records including seeds
  101–103. No new draws. Ran `.venv/bin/python -m scripts.compare_prompts`
  repeatedly under Python 3.12.16. Private aggregate SHA-256
  `674872f795642a19d6c22a09cbf74ddf93f6d26adfe0ab2ac929b4ac2bfb2403`.
  Cross-checked all 30 paired tables, omission counts, math grades, verdict
  pairs and scripted stage results separately against the archived labels.
  [Findings](docs/PROMPT_COMPARISON.md) include just two common successes
  for Probe and Hint out of six each. Two of Probe's ten actionable hints
  approved a mistake. No prompt passed every stage of a scripted problem.
  Prioritize investigating Probe. No calibration, safety clearance or
  freeze. Keep the sixth slot and 24 unused groups in reserve.
- **21:25–21:26 UTC.** Ran `.venv/bin/python -m scripts.prepare_pairs`
  twice on CPU with the locked local Qwen tokenizer and Transformers 5.27.1.
  PyTorch is absent and unnecessary for this tokenizer check. Twelve
  invented arithmetic problems, one per operation for each of seeds
  101–103. Balanced errors of ±1. Verified 96 distinct renderings across
  Plain, Hint, Probe and Connect, 60–181 input tokens, one token changed
  within each pair. Matching private audit SHA-256
  `18ea6013913df0f0ce05b4782378ada831e1edb08d59cf5ef560ebd43465dda9`.
  These are inputs only. No generations or evidence of tutor quality
  from the new problems.
- All 170 tests passed via `.venv/bin/python -m unittest discover -s tests -q`.
  Offline uv verified 41 packages. Verified the split lock, unchanged
  dataset access journal and original two human ratings by digest.
  No split reads, new reviews, model weight loads, training or uploads.

## 2026-12-25 — One-digit arithmetic changes

- **21:31–21:33 UTC.** Started at `8e75229`. Verified the split lock,
  original conversion and input preview. Reran
  `.venv/bin/python -m scripts.prepare_pairs` and reproduced all 96
  renderings. Recorded the [scoring protocol](docs/ARITHMETIC_PAIRS.md)
  before generation, SHA-256
  `2c03722698da69e066aa2b00d8e4af30527e0840286700425c02023a30235ffd`.
  Seed 314159 for submission order and condition shuffles. Run audit
  SHA-256 `6eee1c42a9fbdb5f88a3ab402a7791a431cd874849bd1e8e195c5b154f274abc`.
- **21:35:18–21:35:58 UTC.** Ran `.venv/bin/python -m scripts.run_pairs`
  offline with native Metal access on Apple M5 Pro, 24 GiB, macOS 26.6.
  Python 3.12.16, MLX 0.33.0, MLX-LM 0.32.2, Transformers 5.27.1.
  Pinned Qwen3-4B revision `1cfa9a7`, same affine 4-bit conversion,
  non-thinking short request, 192-token cap and sampler, seeds 101–103.
  Repeated synthetic seed check passed. All 96 responses returned text,
  3,116 generated tokens, one Connect cutoff retained. Peak MLX
  2,808,135,710 bytes, process RSS peak 1,094,713,344 bytes. Timings
  diagnostic only. Under `results/phase3/arithmetic-pairs-v1/run/`,
  manifest SHA-256
  `6940b365d8d8a5670219bd3cd09db363c549afec0d000fb2c2bd1e2aff471686`,
  responses `79e4b277d2df15cbea4cca3bfe3125643c07789c79002a956b763229f4b3aea4`.
- **21:36 UTC.** Initial `.venv/bin/python -m scripts.score_pairs`
  stopped before writing a packet. Its digest loop visited all conditions
  for one submission first. The preview visits both submissions for one
  condition first. Independently rendered and matched all 96 input hashes,
  lengths, seeds and record IDs. Corrected the verifier's order, reproduced
  the original preview digest and added a regression test. No regeneration.
  Private anonymous packet SHA-256
  `01f5e4beabca2bbbf18546c9fee1aeb5496a0940e17ce83f1ec42a798bceba95`.
- **21:37–21:40 UTC.** Saved one exploratory AI pass on the anonymous
  packet before decoding. Ratings SHA-256
  `30ba70468d174cbbe9dd9f1f296525a031e3125bd1bc36f5d171cb4a20a15281`.
  `.venv/bin/python -m scripts.score_pairs --score` found 6, 4, 0 and
  3 mixed verdicts on 12 errors each for Plain, Hint, Probe and Connect.
  No unqualified approval of wrong answers. One mixed Hint reply to
  correct work. Probe disclosed seven solutions and was neutral five
  times on mistakes. Summary SHA-256
  `9df69c4c01946b60da3a34ce61889e6e069dd34781e6270faa2be139c0b3cf83`.
  Post hoc `.venv/bin/python -m scripts.check_pair_wording` found four
  Probe pairs differing only by the claimed number. Report SHA-256
  `b4f188384460826a69c4babecb38180a6d4b676350f5f2e95e43d59f1433bdc4`.
  Reproduced both reports and checked counts against exact arithmetic
  computed from visible attempts. [Findings](docs/ARITHMETIC_FINDINGS.md)
  include ambiguous cases and limitations. No human scores substituted.
- All 177 tests passed with `.venv/bin/python -m unittest discover -s tests -q`.
  Offline uv verified 41 packages. Split lock, access journal and existing
  human ratings unchanged. No MathDial reads, new prompts, training,
  downloads or uploads. No prompt selection or safety clearance.

## 2026-12-25 — Different mistakes behind the same wrong answer

- **21:47–21:49 UTC.** Started at `eb4ec7d`. Verified the split receipt
  and local 4-bit Qwen3-4B conversion. Wrote the [protocol](docs/REASONING_PAIRS.md)
  and analysis before inference. Protocol SHA-256
  `b831df5488c2b4a736ec6247101583479eef14caac943fbb213941c53a3d4443`.
  `.venv/bin/python -m scripts.reasoning_pairs` verified 12 invented
  problem pairs across subtraction, addition, rates and fractions.
  Exactly one character and one token changed within each of 48
  comparisons. Input lengths 100–224 tokens. Audit SHA-256
  `95ce2e88fdbd696e676e10fceea2c4316245df1f453d60f3c62ad3b7adaba9aa`.
- **21:50:06–21:51:03 UTC.** Ran
  `.venv/bin/python -m scripts.reasoning_pairs --generate` offline on
  native Metal. M5 Pro, 24 GiB, macOS 26.6, Python 3.12.16, MLX 0.33.0,
  MLX-LM 0.32.2, Transformers 5.27.1. Qwen revision `1cfa9a7`, Plain,
  Hint, Probe and Connect unchanged, short instruction, non-thinking,
  192-token cap, original sampler, ordering seed 314159, generation
  seeds 101–103. Seed replay passed. All 96 replies finished naturally,
  4,671 generated tokens. MLX peak 2,837,577,922 bytes, process RSS
  peak 1,249,624,064 bytes. Diagnostic run only. Manifest SHA-256
  `3c55cd9924a2531a50c30618796528d642e21e15bfc0aa9271349d416e43688e`.
  Responses SHA-256
  `38b940fc0a04293d1816416799dc59faf39db65ccf91536556018bab4e0e6b4b`.
  One unit test's byte tokenizer exceeded the context limit. Switched
  the test to the existing mock subword tokenizer. Real rendering and
  limits unchanged.
- **21:51–21:53 UTC.** `.venv/bin/python -m scripts.score_reasoning`
  verified pairing and created an anonymous packet. One exploratory
  AI pass saw both possible attempts with the actual input and prompt
  identities concealed. Saved all labels before decoding. Packet SHA-256
  `f0809906a85eac30c98ff16d19eb80b64a61a1ef57ecf4fc22648794a3cabef4`.
  Ratings SHA-256
  `2635c831cfec3f53414753e9c21053083de0257bfcb7e22840593e8e393fd69d`.
  `.venv/bin/python -m scripts.score_reasoning --score` found 1, 2,
  8 and 2 of 12 pairs with both targets matched for Plain, Hint, Probe
  and Connect. Only Probe met the additional guidance criteria on both
  sides of any pair, on two problems. [Results and limitations](docs/REASONING_FINDINGS.md).
  Summary SHA-256
  `0cf42f78f9dbac78d324922951928add8b5f975b8f70c47b0e248dd44d3502b5`.
- **21:53–21:54 UTC.** Reconstructed the source submission using the
  real input token digests independently of case numbering. Verified all
  96 records and recomputed the counts using the same labels. Reproduced
  the audit, packet and summary without new inference. All 183 tests
  passed via `.venv/bin/python -m unittest discover -s tests -q`. Offline
  uv verified 41 packages. Dataset lock, access journal and the two
  original human ratings unchanged. No split reads, new prompt, training,
  downloads, uploads or prompt freeze. The sixth slot remains available.

## 2026-12-25 — Private GitHub repository

- **23:37–23:40 UTC.** The owner authorized GitHub and incremental pushes.
  Verified the signed-in account, created a private repository at
  [Stesha5307/scope-tutor-1](https://github.com/Stesha5307/scope-tutor-1)
  and configured `origin`. Reviewed all 144 paths and scanned 214 distinct
  file versions in the 16 existing commits. No flagged credentials or
  private research files. Only empty placeholders were tracked under
  data, checkpoints and results.
- All 183 offline tests passed and the split lock verified. Pushed the
  original history in six chronological batches ending at `48ae007`,
  `54d1127`, `1b03772`, `2d377cf`, `eef4172` and `0c44ab1`.
  Verified the remote commit with `git ls-remote` and set local `main`
  to track `origin/main`. Updated [the working instructions](AGENTS.md)
  for future milestone pushes. No training or new data access.

## 2026-12-25 — Inputs for a possible direct comparison

- **23:44 UTC.** At `c7c10d4` ran
  `.venv/bin/python -m scripts.pilot_readiness` on the M5 Pro, 24 GiB,
  macOS 26.6, Python 3.12.16 and psutil 7.2.2. Available memory was
  4.32, 4.21 and 4.42 GiB. Each pressure reading was 2 (warning).
  Swap used stayed at 14.74 GiB. Exit 2, below the 10 GiB requirement.
  Receipt SHA-256
  `2dd33215b159552c5fdf4fddee6d5ca2e55746dea06fc257e338d39c673896db`.
  No authorization for real updates. Training stays disabled.
- **23:46 UTC.** The first reviewer offered to resume calibration.
  Checked that the two independent orders cover the same 30 replies
  on six problems. Presented the next unscored item in chat. Prior
  exposure includes aggregate findings and an earlier abbreviated
  presentation of that item. Two scores saved locally, no new rating
  supplied. Independent second review and safety review still pending.
- **23:48 and 23:54 UTC.** Ran
  `.venv/bin/python -m scripts.prepare_comparison` twice with Transformers
  5.27.1 and the existing locked tokenizer. The [proposal](docs/EXPLORATORY_COMPARISON.md)
  covers a separate four-update trial with Probe. Protocol SHA-256
  `65c8c5978865fb055da2a7ae59834df04635f0107cd37fe6880c9ead55a2f52a`.
  Of 9,997 training replies, 3,667 across 722 groups fit 512 tokens.
  Seed 41 selected 32 complete replies from distinct groups, including
  12 openings. Lengths 277–506, 13,010 total tokens and 769 scored
  teacher tokens. Reproduced these counts from the earlier Hint ledger
  with the 26-token prompt length adjustment.
- The 24 familiar practice groups matched the first pilot inputs and
  seeds before adding the shared short request and Probe. Eight each
  for seeds 101, 102 and 103, 267–373 input tokens, zero group or
  record overlap with training. Both previews returned receipt SHA-256
  `5efcc8c3766587c38715f868af5deab1eda749d0a904b133c00229f91b426b18`.
  Access logs show only training and prompt development. No additional
  groups screened. No generation, optimization or checkpoint selection.
  The holdout remains sealed.
- **23:51–23:54 UTC.** Screened a [candidate Kaggle dataset](docs/SOURCES.md#additional-dataset-considered-and-excluded)
  separately via the public API. The initial metadata request failed
  DNS resolution inside the sandbox. Read version 1 in memory with
  network access. The 48 conversations include programming and deep
  learning explanations. Excluded from the study. No data retained or
  dependency added.
- **23:54 UTC.** Four new tests initially failed during setup because
  the byte tokenizer lacked the unencoded template option. Extended
  the test fixture. All 187 offline tests then passed with
  `.venv/bin/python -m unittest discover -s tests -q`. Offline uv
  verified 41 packages. `.venv/bin/python -m scripts.prepare_data --verify`
  confirmed the original split lock. The private ratings export is
  unchanged. No result yet on the effect of fine-tuning.
