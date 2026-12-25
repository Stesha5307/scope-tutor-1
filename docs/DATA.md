# MathDial split record

Phase 2 completed on 2026-12-25. The [locked receipt](../configs/mathdial.lock.json)
contains only aggregate counts, settings and file digests. Raw content, per-row
manifests, references, excluded indices and access logs stay out of Git.

| Purpose | Problem groups | Dialogues |
| --- | ---: | ---: |
| Training | 722 | 1,561 |
| Prompt development | 78 | 169 |
| Checkpoint selection | 77 | 158 |
| Sealed test | 154 | 334 |
| **Total retained** | **1,031** | **2,222** |

The two validation subsets together contain 155 groups and 327 dialogues.
Forty of the 2,262 source rows were excluded. Thirty-six had empty turns, three
had unresolved speakers and one contained a role marker within a message.
This may change the distribution of dialogue types. Preserve these counts
when reporting results.

## Verify the current workspace

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m scripts.prepare_data --verify
```

Verification compares the local and tracked locks, checks the data settings
digest and inspects the file modes of the mixed source and sealed directory.
It never reopens their contents. The on-disk content checks ran in staging
before sealing. The tests use invented examples and the aggregate lock.

## Reproduce in an empty data workspace

After [environment setup](../README.md#reproduce-phase-1), the following two
commands reconstruct the data in a new checkout. The downloader uses public
metadata and the pinned training file only. Existing builds reject overwrites.
Do not create extra copies to inspect held-out data.

```sh
.venv/bin/python -m scripts.fetch_mathdial
.venv/bin/python -m scripts.prepare_data
```

The [source](SOURCES.md) is `eth-nlped/mathdial` at
`acc3878459e0bd8c04ab840056572f0b8b1abe1f`. The downloader checks the Hub
revision and CC BY 4.0 metadata, byte count and Git blob identity, then records
SHA-256. Reproductions must also match the committed source digest. We never
fetch upstream `test.jsonl`. The published split contains seen problems, so
our results will not be directly comparable with scores on that split.

## Construction rules

1. Read UTF-8 JSONL as one conversation per source line. Require a nonempty
   ID, question, student attempt, reference answer and conversation. Parse
   `|EOM|` boundaries and teacher/student labels. Accept a named student only
   in a two-speaker conversation with Teacher when the alias is alphabetic,
   matches the first word of the student profile exactly ignoring case and
   passes the role checks. Never include the profile or role alias as a field
   in inputs. Text itself may still contain names. Remove the four teacher
   action tags and join consecutive same-role fragments with a newline.
   Reject ambiguous or empty turns. No teacher examples are expanded yet.
2. Match IDs and canonical questions after Unicode NFC, full-width ASCII and
   minus folding, whitespace collapse and case folding. Preserve values,
   operators and units. Also match normalized initial work, complete role/text
   dialogue fingerprints and every prefix before a teacher turn, including
   the attempt. Any shared key joins a component transitively. Repeated
   identical question/attempt/dialogue combinations keep the first source row.
3. Construct a second question pattern masking numeric tokens and title-case
   words as a proxy for names. Merge exact patterns. For distinct patterns,
   use an inverted index to enumerate pairs sharing token trigrams. Compute
   Jaccard similarity on trigram sets, using the whole pattern for fewer than
   three tokens. Merge scores ≥0.80. Quarantine both connected components
   for scores ≥0.65 and <0.80 if still distinct after all merges. These bounds
   were set on synthetic cases before acquisition. Zero distinct pattern
   pairs met either threshold. This lexical audit cannot rule out semantic
   paraphrases or pretraining exposure.
4. Hash the sorted unique (ID, normalized question) pairs for each retained
   component. Order by SHA-256 of the seed, domain `split` and group digest,
   breaking ties by group digest. The [implementation](../scripts/mathdial.py)
   uses a newline-terminated JSON encoding. Use seed 314159 and largest
   remainder allocation for 70/15/15% of groups, ties in train/validation/test
   order. Reorder validation with domain `validation` and assign alternate
   groups to prompt development and selection, starting with prompt development.
5. Reconcile all source rows exactly once as retained or excluded. Fail on
   shared groups or fingerprints across partitions or an unresolved near
   match. Construct outputs in two separate Python processes, compare every
   file digest and the entire receipt, then verify staged files before sealing.
   The recorded audit found zero conflicts under these rules.

## Access boundary

- `scripts.data_store.load_development(stage)` accepts only `train`, `prompt`
  or `selection`. It verifies the receipt and requested file digest and rejects
  redirection or extra hard links. Choose only the subset needed for that
  research stage. Never hand the complete source or a Hub ID to a trainer.
- Each stage under `data/processed/development/` has `records.jsonl`,
  `references.jsonl` and `manifest.jsonl`. Development inputs contain question,
  student work and join IDs. The IDs must never enter prompts. Only training
  records additionally carry the role-mapped conversation. Later turns for
  other stages are segregated with grading references. The records are
  intermediate data, unsuitable for direct use with `mlx_lm.lora`. Audit
  visible work and construct causal prefixes before tokenization.
- Test records, their reference answers, the row map and an exclusion ledger
  reside in `data/splits/sealed/`. Test files, the sealed directory and the
  original mixed training source are mode `000`. The project has no test
  reader. Preserve this state until the freeze described in the
  [research plan](../RESEARCH_PLAN.md). Keep the access log at
  `data/splits/access.jsonl`. It records construction and project reader events.
  Permissions guard against accidental reads. The owner can change them,
  and the project log cannot detect arbitrary direct filesystem access.

## Precision limit

Only 154 held-out groups are available before eligibility checks. One scored
case per eligible group and paired resampling mean that additional dialogues,
ratings and seeds do not increase the independent group count. For illustration,
if the standard deviation of group differences were 0.50 and all 154 were
eligible, a normal approximation gives a 95% half-width of about 7.9 percentage
points (`1.96 × 0.50 / √154`). This hypothetical value is not a measured
interval. Use validation outcomes for the planned precision analysis before
opening the holdout. A five-point gain may be hard to distinguish from noise.
