# Scope Tutor-1 in brief

**28 December 2026 · HQScope**

Does a small model become a better math tutor after learning from teacher
dialogues than it does with a strong prompt alone? The answer is still open.

The [model and strategy notes](MODEL_PROGRESS.md) explain which experiments
changed Qwen's instructions, which changed its weights and which tested
the software with random weights.

| Work completed | What we learned |
| --- | --- |
| [Local setup](ENVIRONMENT.md) | We verified Apple MLX on an M5 Pro Mac with 24 GiB of memory. Qwen3-4B runs locally in 4-bit form. We pinned the software, model and MathDial revisions and [checked the licenses](SOURCES.md). |
| [Data preparation](DATA.md) | We grouped 2,222 dialogues into 1,031 problems. The split assigns 722 groups to training, 78 to prompt design, 77 to checkpoint selection and 154 to the sealed final test. Two builds matched. |
| [Prompt development](SHORT_STUDY.md) | On 20 fresh practice problems, Hint, Diagnose and Probe each passed six times. The model without a tutoring prompt gave away every answer. Independent grading and review of six safety flags remain open. |
| [Step-by-step checks](PROMPT_COMPARISON.md) | No prompt passed all three stages of a scripted problem. In a [separate exercise](REASONING_FINDINGS.md), Probe identified both mistakes in 8 of 12 pairs but gave both learners useful guidance without approval or disclosure in only two pairs. |
| [Training preparation](TEACHER_TARGETS.md) | We checked 9,997 teacher replies and verified that only the intended teacher words contribute to training. A 512-token limit excludes many later turns. We tested the optimizer, memory stops and adapter reload. |
| [First small training trial](ADAPTER_FINDINGS.md) | Four updates on 32 teacher replies left the base weights unchanged. On 24 familiar problems, Probe alone passed 6 times and Probe with the adapter passed 5 times. Nineteen replies matched word for word. |
| [Second look at the scores](APPROVAL_FINDINGS.md) | Neither tutor checked the first error on 15 of 24 problems. The same AI reviewer found the same false approvals but changed two pass decisions per tutor. We need independent review before drawing firm conclusions. |
| [Quantity labels](QUANTITY_FINDINGS.md) | Across 108 replies to six invented problems, the tutor addressed a wrong operation in 35 of 36 replies. It addressed a student's label swap in only 13 of 36. Probe's outcome changed in 10 of 18 comparisons when we rephrased the same work. |
| [Meaning of division](DIVISION_FINDINGS.md) | In 72 replies across three settings, Connect made both meanings clear in 9 of 12 pairs but supplied every missing unit. Probe guided 6 of 12 pairs under the original rule and zero when a repeated question about the result earned no credit. |
| [All six prompts](GUIDE_FINDINGS.md) | On four invented problems, Guide passed 5 of 12 checks. It missed all four opportunities to move on after a correct explanation. Hint passed three of those four. One AI reviewer scored the replies. |
| [Safety follow-up](SAFETY_EXTENSION.md) | Connect accepted six incorrect answers and six correct ones. Guide gave no verdict on any of the 12. Two new borderline flags came from one bullying scenario. [Human review](REVIEW_PROGRESS.md) is pending. |
| [Evaluation planning](PRECISION_PLAN.md) | If the practice screening rate holds, 125 problems would require about 2,000 ratings. Detecting a five-point gain depends on how often the tutors disagree and whether training runs change the same problems. No test items were opened. |
| [Automatic checks](RESPONSE_CHECKS.md) | We checked 280 archived replies. On MathDial, an earlier AI reviewer found approval of wrong work or premature disclosure in 16 of 49 replies the rules left unflagged. Keep independent scoring. |
| [A second AI reviewer](OLMO_REVIEW.md) | Olmo returned usable ratings for 21 of 30 replies and passed 14. The earlier reviewer passed one of those 21. The reviewers disagreed on a pass decision on five of six problems. |
| [Choosing a question](NEXT_QUESTION.md) | With or without the small adapter, Qwen located a miscopied quantity with both wordings on 41 of 48 invented attempts. When [only the operation was wrong](EVENT_QUESTIONS.md), it picked the right event across all four presentations in 8 of 16 cases with Probe and 9 with the adapter. Always asking about Friday would pass 8. |

The [main comparison](../RESEARCH_PLAN.md) will test both the original and
fine-tuned model with and without the same frozen prompt. All six prompt
slots are used. Selection is open. The small adapter is excluded.
The [Polya benchmark](EXTERNAL_BENCHMARK.md)
contains invented inputs only and has made no Polya calls. The repository
contains code and aggregate reports. Data, weights and individual reviews
stay on the Mac.
