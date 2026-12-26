# Offline comparison with Polya

**Preparation only.** The practical question is how a fixed version of
Polya (external system E) responds to the same student work as Qwen.
This is a descriptive system comparison. Different models, tutor
instructions, tools and decoding policies can all affect the result.
[The main experiment](../RESEARCH_PLAN.md) still estimates C minus B
with Qwen and MathDial alone. E cannot select a prompt or checkpoint,
supply labels, or determine whether fine-tuning caused an improvement.

## What is ready

The [synthetic reasoning exercise](REASONING_PAIRS.md) supplies 12
invented problems across subtraction, addition, rates and fractions.
Each has two submissions with the same wrong result. One contains a
copying error and the other a reasoning error. The 24 student messages
include the original request for at most 50 words. Keep all 24 in their
original deterministic order. Each seed from 101 to 103 occurs eight
times. No student records, MathDial examples, safety challenges or test
cases enter this benchmark.

We already have 96 replies from unmodified 4-bit Qwen3-4B under Plain,
Hint, Probe and Connect. Include all four to avoid selecting a favorable
baseline after seeing the earlier findings. These are four prompt
settings on one model. No adapter has been trained. If the final A–D
systems are later compared with E, use a separate version with their
frozen configurations and the same visible messages. Preserve this
practice run unchanged.

## Prepare and verify

Run from the repository root. The first command works without models
or private results. The second needs the original research archive.

```sh
.venv/bin/python -m scripts.external_benchmark
.venv/bin/python -m scripts.external_benchmark --verify-archive
```

The [offline script](../scripts/external_benchmark.py) writes only
`requests.json` and `manifest.json` during preparation under
`results/phase3/external-v1/`. It rejects altered inputs or existing
outputs with different bytes. The request file contains only an opaque
`id`, a `seed` and the exact user `message`. The manifest records the
expected Qwen archive digest, source hashes and request digest. The
verification step checks the original run, input digests, order and
seeds. The archive and answer key stay outside the request file.

No stage connects to a service, loads weights or reads a production
repository. No external replies have been collected in preparation.

## Contract for a future offline run

Use an authorized, isolated test setup only. Freeze one system revision
and archive its configuration locally before seeing any responses.
Include model, tutor instructions, tools, decoding, seed support,
hardware, timing method and any cost basis in that record. Keep it
free of credentials. Maintain native tutor instructions, start fresh
for each request, and show only `message` to the tutor. Use the assigned
seed if supported and record any differences in settings. Do not send
the request file to a live app or paid service.

A future `external.json` in the private output directory must contain
`source` set to `offline-synthetic`, a fixed `revision`, `settings_sha256`,
`requests_sha256` and an array named `responses`. Use lowercase SHA-256
hex digests of the actual files. Each response includes exactly these fields.

| Field | Meaning |
| --- | --- |
| `id` | Request identifier, once each in any order |
| `input_sha256` | SHA-256 of the observed UTF-8 user message, without adding a newline |
| `seed` | Applied integer seed, or `null` for every row if unsupported |
| `text` | Exact visible reply, empty on failure |
| `finish` | `stop`, `length`, `refused` or `failed` |
| `seconds` | Nonnegative elapsed seconds, or `null` if unavailable |
| `cost_usd` | Nonnegative measured cost, or `null` if unknown |

The loader checks pairing and declared provenance. Those checks cannot
independently verify how a third party collected the replies. Preserve
the original export. Never silently omit failures or fill gaps with
simulated replies.

## Later independent review

Only after a complete offline export exists, use
`.venv/bin/python -m scripts.external_benchmark --blind`. It rebuilds
the Qwen inputs and makes a fresh `anonymous.json` with 120 items. It
keeps the decoding key in memory, separates repetitions of each problem
by 12 positions and omits system identifiers, timing and past ratings.
Each item has the visible message, reference answer, reply and new ID.
The reply itself might reveal its source.

A separate evaluator can score individual items using only the
[anonymous rubric](../evaluation/external_rubric.md). Keep the evaluator
independent of both systems. Record its exact revision and configuration.
A single AI review is exploratory. No personal ranking is required.
Store its output as `scores` in `ratings.json` with `judge_revision`,
`settings_sha256` for the evaluator configuration, `packet_sha256` for
the anonymous file and `rubric_sha256` for the rubric. Lock the labels
before running `.venv/bin/python -m scripts.external_benchmark --score`.
The scorer checks the source packet, rubric, coverage and repeated
judgments before writing a private `summary.json`.

Apply the [existing success rule](../evaluation/README.md). Blank,
failed and refused responses count as failures. Blank replies receive
no invented component scores. Score truncated replies as displayed.
Report component distributions and successes out of 24. For each of
the 12 problems, require success on **both** attempts. Compare each
Qwen setting with E by counting problems where both pass, either alone
passes or neither passes. Treat the 12 pairs as descriptive observations
from four familiar templates. Avoid statistical claims of superiority,
general safety or student learning.

Report median available nonfailed call times with counts. Qwen measured
generation time on the research Mac. Other timing boundaries may differ.
Report total cost only with complete measurements. Missing costs stay
unknown. Historical timings cannot establish an end-to-end speed advantage.
