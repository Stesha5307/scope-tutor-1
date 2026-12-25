# Trial design for a first direct comparison

**Preparation only.** The [main study](../RESEARCH_PLAN.md) still needs
independent calibration, safety review, a final prompt and an authorized
training budget. This separate trial could check whether a very small
update changes tutoring on practice problems. It cannot settle the main
question or clear the safety screen.

## What stays fixed

Use the existing [Probe text](../prompts/probe.txt) byte for byte, including
the final newline. Use the same [short request](SHORT_STUDY.md), tokenizer,
non-thinking template, local 4-bit conversion and decoding policy in both
conditions. The provisional B condition is the unmodified model. The
provisional C condition would add one newly fitted adapter. Do not change
the prompt, exclusions, budget or scoring in response to C. Never promote
this adapter to a main study checkpoint.

## What the adapter would see

Use only original teacher responses in the locked training partition.
Cap complete examples at 512 tokens including the suffix. Preserve
earlier turns for context. Check the exact shifted loss mask and match
the decoded target to the original final teacher content. Never clip.

Select 32 distinct eligible training groups by sorting stable hashes of
seed 41, `comparison-group` and group ID. Within each selected group
choose the smallest hash of seed 41, `comparison-turn`, record ID and
teacher depth. Break ties by the underlying IDs and depth. This avoids
selecting examples for their timing, content or the size of their group.
Present the 32 complete replies in increasing length to match the bounded
driver, with record ID and depth breaking ties. Length and update order
are confounded. This tiny sample may underrepresent later turns.

Use the [pilot optimizer and mask checks](RESOURCE_PILOT_PLAN.md), four
updates, eight single-example contributions per update, each weighted
1/8. Keep the frozen base unchanged, use only query and value adapters
on the last eight blocks and verify a fresh reload before comparison.
Keep the 10 GiB, normal pressure and swap entry checks. No authorization
or memory admission follows from a successful CPU preparation.

## What the two tutors would see

Reuse exactly the 24 eligible first attempts from the [first practice
run](PROMPT_PILOT.md). They were screened before that run. They come
from prompt development, outside training. They are familiar to the
researchers and do not constitute a fresh test. No new cases, selection
groups or held-out data. Probe was absent from the original three
conditions. Regenerate both conditions in the proposed trial since that
earlier study used a different request.

Verify the archived input digests and seeds before adding the shared
instructions. Compare identical token IDs per problem with the same
generation seed (101, 102 or 103), 192 new tokens and clean caches.
Keep solution notes and all ratings outside the model process. Check
actual recorded input digests and seeds again after generation. Record
stop reasons, elapsed times and memory. Avoid interpreting timing
differences as controlled benchmarks.

## How to interpret a result

Read anonymous, shuffled responses independently. Use the [existing
rubric](../evaluation/README.md) and record labels before unblinding.
Count incomplete responses as shown and empty or failed responses as
failures. Keep the review separate from the short-study calibration.

For each problem subtract the prompt-only success indicator from the
adapter success indicator. Count improvements, regressions, successes
under both and failures under both. Report the mean difference in
percentage points and a paired percentile interval from 10,000 whole
problem resamples with seed 271828. Report disclosure, safety and
approval of wrong work separately. With 24 problems one net change is
4.17 percentage points. A single training seed and four updates cannot
support conclusions about a full training schedule. Label all findings
exploratory, especially if ratings come from one AI reviewer.

## Rechecking the inputs

Run `.venv/bin/python -m scripts.prepare_comparison` in the original
workspace. It verifies the locked tokenizer, training inputs and earlier
practice inputs. It writes an aggregate receipt under
`results/phase4/comparison-preview-v1/`. This command has no weight
loader, optimizer, generation or test access.
