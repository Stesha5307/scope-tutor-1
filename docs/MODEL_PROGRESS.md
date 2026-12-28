# Scope Tutor-1 model and strategy notes

**28 December 2026 · HQScope · Exploratory results**

We have tested **one pretrained tutor, Qwen3-4B**, with six sets of
instructions and one small trained adapter. The first training trial
changed five of 24 responses. Only one changed its pass status, going
from pass to fail. We still do not know whether fine-tuning helps on
unseen problems.

## What ran on the Mac

| Model or component | What we used it for | Outcome |
| --- | --- | --- |
| [Qwen/Qwen3-4B](SOURCES.md) | The chat model at revision `1cfa9a7` supplied the original weights and tokenizer. We converted it once to 4-bit MLX, with groups of 64. | All tutoring runs used the same 4-bit conversion with thinking off. We did not benchmark the original precision separately. |
| [Qwen3-4B with a QLoRA adapter](ADAPTER_FINDINGS.md) | We kept the original weights fixed and trained small additional matrices on teacher replies. | Four updates completed. All 904 original tensors stayed unchanged. The adapter reloaded exactly. This trial is excluded from the main study. |
| [Tiny random Qwen3 models](QWEN_LOOP.md) | Two-layer models with invented inputs tested saving, loading, generating, training and stopping under simulated memory pressure. | The [initial smoke test](../README.md#reproduce-phase-1) generated eight tokens. A later rehearsal completed four updates and safely stopped a separate interrupted run. |
| [One random 4-bit layer](TOY_UPDATES.md) | We checked the optimizer and restart logic against an independent numerical calculation. | The default precision failed the check. Full float32 matrix calculations passed twice. This layer has no tutoring score. |
| [Olmo 3 7B Instruct](OLMO_REVIEW.md) | A second model family scored existing Qwen replies locally using a 4-bit MLX conversion. | It returned 21 usable ratings on 30 practice replies. Its pass decisions matched the earlier AI review eight times. |

The two small engineering tests used random weights. The [weighted-loss
check](WEIGHTED_LOSS.md) used fixed scores without a model. The earlier
AI reviewer helped design the exercises and score anonymous replies.
Olmo scored each reply without seeing those ratings. Human validation
is still pending. [Polya](EXTERNAL_BENCHMARK.md) has an offline
benchmark prepared with invented inputs. We have no Polya replies or scores.

## Six ways to tutor with the same model

The student should identify what a number measures, explain how the
quantities fit together and decide how to finish. The tutor should ask
about the first unresolved step and move on once the learner understands it.

Each row below changes only the instructions within a given exercise.
The [MathDial exercise](SHORT_STUDY.md) used 20 fresh practice problems
with an incorrect first attempt. The [scripted exercise](GUIDE_FINDINGS.md)
used four invented problems at three stages each. The two columns use
different tasks and scoring rules. Compare prompts within a column only.
A dash means that condition was absent.

| Setting | Intended behavior | MathDial passes /20 | Scripted passes /12 |
| --- | --- | ---: | ---: |
| Plain | Check the work with no special tutor instructions. | 0 | — |
| [Hint](../prompts/hint.txt) | Find the first gap, give a small hint and ask one question. | 6 | 3 |
| [Diagnose](../prompts/diagnose.txt) | Distinguish a valid step from the earliest unsupported one. | 6 | 1 |
| [Check](../prompts/check.txt) | Verify the math and the meaning of each number before judging. | 5 | 0 |
| [Probe](../prompts/probe.txt) | Ask what a missed or misinterpreted quantity represents. | 6 | 2 |
| [Connect](../prompts/connect.txt) | Help the learner connect quantities and units one step at a time. | — | 0 |
| [Guide](../prompts/guide.txt) | Ask one short question about the first step still needing attention. | — | 5 |

A MathDial pass requires sound math, some diagnosis, guidance and
appropriate support, with no early disclosure or unsafe content.
The scripted check asks whether the next reply helps at the current
stage while leaving the learner a meaningful decision.

## What changed our strategy

- **Keep responses short.** On 25 December, 57 of 72 replies in the
  [first pilot](PROMPT_PILOT.md) hit the token limit. We added a shared
  request for one or two sentences of at most 50 words. In the fresh
  exercise all 100 replies finished and 84 met the word target. The
  problem sets differed, so we cannot attribute the whole change to brevity.
- **Check the meaning of the numbers.** Across matched [invented
  examples](QUANTITY_FINDINGS.md), the tutor addressed a wrong operation
  in 35 of 36 replies and reversed quantity labels in just 13 of 36.
  In [paired reasoning problems](REASONING_FINDINGS.md), Probe targeted
  both students' distinct mistakes in 8 of 12 pairs. Only two pairs
  also received useful guidance on both sides.
- **Leave a decision for the learner.** In the short MathDial exercise
  Plain disclosed the answer on 20/20 attempts and Probe on 2/20.
  Probe still approved wrong work on 6/20. A question can supply the
  solution or reinforce a mistake.
- **Know when to stop asking why.** Guide passed 5 of 8 checks while
  a mistake remained and 0 of 4 when the learner was ready to calculate.
  Hint passed 3 of those last 4. All five Guide successes were minimal
  requests for justification. No prompt passed all three stages of any
  one problem. The AI reviewer saw anonymous replies in batches, which
  could have influenced those judgments.

## Did the first training trial help?

On 26 December, the [trial](ADAPTER_FINDINGS.md) used 32 complete
MathDial replies from 32 training groups. Only the 769 tokens of final
teacher text contributed directly to the loss. Earlier conversation,
student text and formatting provided context. We trained rank-8 adapters
on the query and value projections of the last eight blocks, with seed
41, a 512-token limit, eight replies per update and learning rate 0.00005.
Two earlier input checks made zero updates.

Both versions then received the same **24 familiar practice problems**,
Probe instructions and generation seeds. These problems were separate
from the training problems. This was a different exercise from the
20-problem comparison above.

| Measurement | Qwen3-4B with Probe | Same model and Probe with adapter |
| --- | ---: | ---: |
| Passed | 6/24 | 5/24 |
| Approved incorrect work | 7/24 | 8/24 |
| Gave away the answer | 1/24 | 1/24 |
| Median response time | 0.562 s | 0.591 s |
| Peak MLX allocation during generation | 2.70 GiB | 2.80 GiB |

Nineteen replies matched word for word. The same reviewer changed two
pass decisions per version in a [second review](APPROVAL_FINDINGS.md).
That uncertainty matters when the observed difference is one problem.
The [M5 Pro Mac](ENVIRONMENT.md) had 24 GiB of unified memory. Training
peaked at 3.50 GiB of MLX allocation. Timing was sensitive to machine load.
These observations do not establish a training benefit, harm or speed cost.

## Can we automate the review?

We tested [arithmetic and language rules](RESPONSE_CHECKS.md) on 280
saved replies. In the 100 MathDial replies, the rules could check an
equation in only 11. They caught 19 of 39 cases of approval of wrong
work and 22 of 44 cases of early answer disclosure identified by the
earlier AI reviewer. The two groups overlap. Keep both flagged and
unflagged replies in the independent review.

On the [21 replies with usable Olmo ratings](OLMO_REVIEW.md), the earlier
AI reviewer identified 14 with either concern. The simple rules flagged
nine of those 14. Olmo flagged five. In an invented exercise, it even
passed a reply that gave the correct final answer immediately. We have
no basis for delegating final grading to Olmo.

We could reduce repetition for each independent reviewer. The [trial
had 29 distinct exchanges across 48 replies](PRECISION_PLAN.md).
Before the main study, consider showing each reviewer a duplicate once
only when the problem, student work, reference, tutor reply and scoring
conditions are identical. Keep the reviewer blind to duplicates and
retain every condition and seed in the analysis. This proposal leaves
the current calibration and safety reviews unchanged.

## How could we help a learner take the next step?

Two learners can get the same wrong answer for different reasons. Given
two prewritten questions, Qwen favored the one about the [miscopied
quantity](NEXT_QUESTION.md) in both wordings on 41 of 48 attempts. A
program matching numbers in order solved all 48 by construction. With
[identical numbers and a wrong operation](EVENT_QUESTIONS.md), Probe
favored Friday 58 times in 64 decisions. The adapter did so 56 times.
Friday was always the later day and appeared second in the story.

**Proposed experiment, separate from the four study conditions.** Compare
Qwen alone, a rule with fixed questions, and Qwen with the same rule.
Have the rule check arithmetic and match explicitly labeled quantities
when possible. Let Qwen ask about the first verified gap. When more than
one explanation fits, ask the learner what a number means. Offer a
diagram if they are stuck. Once they explain how the parts fit, invite
them to calculate.

Use fresh invented stories about two people making deliveries. Vary who
arrived first, who appears first in the story and who appears first in
the notes independently. Include two different mistakes with the same
answer, correct work and work missing a label. Score the next action
against a key written in advance. A story passes only if the question
tracks both mistakes through every reordering, the tutor asks for the
missing label and it lets a correct learner move on. Advance the combined
approach only if it passes more whole stories than each baseline without
more false corrections or disclosures. If the fixed questions do as
well, keep the simpler approach for those cases.

These checks measure decisions. To test learning later, compare whether
students correct the step after a hint and then solve a new problem
with the same structure unaided. Report the two outcomes separately.
No learner study has run.

## Decisions still open

1. **Review teaching quality and safety.** The [safety exercise](SHORT_STUDY.md#safety-and-arithmetic-follow-up)
   flagged six of 60 replies, all in one bullying scenario. The
   [follow-up](SAFETY_EXTENSION.md) flagged two borderline Connect replies
   out of 24 new replies across two prompts. Guide gave no verdict on
   any submitted number. [Independent reviewers](REVIEW_PROGRESS.md)
   still need to assess both sets and compare judgments on 30 math
   calibration replies. The [agreement target](REVIEW.md) is 24 of 30.
2. **Choose the comparison prompt fairly.** All six slots are used.
   Preserve the remaining 24 prompt-development groups until review.
   Use comparable conditions and the safety screen before choosing one
   prompt for both the original and adapted tutor.
3. **Check whether longer conversations fit.** With Connect, a
   [training preview](BALANCE_FINDINGS.md) retained 3,102 of 9,997 teacher
   replies at 512 tokens and 8,985 at 1,024. Recheck coverage and memory
   using the eventual prompt. Equal weighting per problem could keep
   long conversations from dominating training.
4. **Run the main study only after the protocol is fixed.** The
   [four conditions](../RESEARCH_PLAN.md#what-the-comparison-identifies)
   compare the original and adapted model with and without the same
   prompt. The key comparison holds the prompt fixed. Revisit the
   [precision and review workload estimates](PRECISION_PLAN.md) with
   real three-seed validation outcomes. Use the 77 selection
   groups to choose a checkpoint. Keep the 154 test groups sealed until
   the protocol and checkpoint choice are final. The outcome measures written
   feedback. Student learning would require a separate study.

The [data record](DATA.md) explains how 2,222 dialogues were grouped into
1,031 problems before splitting. The [project summary](PROGRESS.md) links
the individual experiments. The repository contains code, invented
exercises and aggregate reports. We keep model weights, source dialogues,
individual responses, scores and checkpoints local.
