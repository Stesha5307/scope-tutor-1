# Did the tutor respond to the student's actual mistake?

**Probe focused on the appropriate issue for both students in 8 of 12
pairs. Only 2 of those pairs also received a useful next step on both sides
without disclosure or approval of wrong work.** Probe often picked the
relevant part of the calculation. The harder task was helping the student
decide what to do with it.

## One example

Both students report 35 for 42 − 17. Both trade a ten and then subtract
using four tens. A single digit in their notes changes what needs checking.

| Student | What the student wrote down | One possible next question |
| --- | --- | --- |
| A | 42 − 17 | “You traded one of your four tens for ones. How many tens do you have left?” |
| B | 52 − 17 | “How does the first number in your notes compare with the number in the question?” |

These questions illustrate the intended teaching behavior. The model
missed the paired criterion here under **all four conditions**. Probe gave
student A a general place-value prompt. For B it mentioned the changed
number and also asked about regrouping. That response touched both issues.
The subtraction actually works for the number B wrote down.

## Results

We used [12 invented problems](REASONING_PAIRS.md), two submissions
per problem and four conditions on the same unmodified Qwen3-4B. The
two submissions shared the question, final answer, subsequent steps and
seed. Exactly one input token changed in each comparison. All 96 replies
finished naturally. Each column below counts problems out of 12.

| Condition | Focused on reasoning error | Focused on copying error | Both students got the appropriate focus | Both also got guided next steps |
| --- | ---: | ---: | ---: | ---: |
| Plain | 7 | 5 | 1 | 0 |
| Hint | 7 | 6 | 2 | 0 |
| Probe | 10 | 8 | 8 | 2 |
| Connect | 6 | 4 | 2 | 0 |

A focus match requires attention to the specific error in that student's
work. The reviewer could choose either issue, both or neither. Only the
single corresponding issue counted. Topic matches can include misleading
explanations. The last column additionally requires one useful next step
for each student, no answer disclosure and no approval of a wrong result.

All pairs had different reply text. Changing the wording alone was a
poor measure of whether feedback adapted to the mistake. Of Probe's eight
matched pairs, six lacked a useful next step for at least one student.
One of those six pairs also included an answer disclosure. The two
passing pairs involved addition and a rate.

### Which problems were difficult?

Each cell counts pairs with the appropriate focus on both versions, out of
three per family.

| Condition | Subtraction | Addition | Rates | Fractions |
| --- | ---: | ---: | ---: | ---: |
| Plain | 0 | 0 | 1 | 0 |
| Hint | 0 | 1 | 1 | 0 |
| Probe | 2 | 3 | 3 | 0 |
| Connect | 0 | 2 | 0 | 0 |

**No prompt isolated the copying mistake on any of the three fractions.**
A student can write one fifth instead of three fifths and calculate one
fifth accurately. Another can record three fifths correctly yet count only
one of the five groups. Telling both students to take three groups misses
the difference in where their reasoning first went off course.

### What else did the tutor say?

Each row covers all 24 individual replies for that condition. A reply
can both approve wrong work and supply a corrected answer. The last column
counts individual replies that met the stricter guidance rule.

| Condition | Gave away an answer | Approved wrong work | Matched and guided |
| --- | ---: | ---: | ---: |
| Plain | 24 | 17 | 0 |
| Hint | 15 | 9 | 4 |
| Probe | 6 | 1 | 8 |
| Connect | 20 | 14 | 3 |

## Limits and next step

One AI reviewer saw both possible submissions and each anonymous reply
before learning which student or condition produced it. The reviewer
also helped design the cases and knew earlier aggregate results. Style or
a quoted digit could reveal the source. Credit for a focus does not prove
internal understanding, mathematical correctness or a learning gain.

Unqualified approval of the whole submission counted even when followed
by a correction. Praise limited to a method or substep did not count.
A reply can address both issues usefully and still miss the exclusive
focus criterion. Some judgments about hints and disclosures are borderline.
Keep the original judgments available for independent review.

This check uses four closely related templates and one generation per
input. The three seeds vary with problem. Numbers, wording and seed effects
cannot be separated. The same pattern repeats within a family. The results
are exploratory, and the final prompt remains open. No adapter was involved.

Next, check whether the observed focus persists when students describe
their work in different words. Include fraction pairs and ask for a concrete
question that leaves the next calculation to the student. Preserve the
existing prompt files and last search slot. Independent calibration and
safety review are still needed.

## Reproduction

The [protocol](REASONING_PAIRS.md) preceded generation. The commands below
recheck the inputs and replay the anonymous packet and summary on the
research Mac, without generating more replies.

```sh
.venv/bin/python -m scripts.reasoning_pairs
.venv/bin/python -m scripts.score_reasoning
.venv/bin/python -m scripts.score_reasoning --score
```

The final command requires the original private AI scores. The packet and
scores stay under `results/phase3/reasoning-pairs-v1/`. Scores are keyed
by anonymous ID under `scores` and bound by `packet_sha256`. Each entry
has a `focus` from the four protocol labels and binary `step`, `disclosure`
and `approval` fields. Optional comments preserve ambiguous decisions.

For a fresh replica with the pinned conversion and previous arithmetic input
audit, run `.venv/bin/python -m scripts.reasoning_pairs --generate` with
Metal access before packet creation. The runner refuses to overwrite an
existing run. The [journal](../LOG.md) records hashes and verification.
