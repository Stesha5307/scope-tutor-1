# Prompt development

Two candidates were registered before the first practice run. The
[short hint](hint.txt) and [diagnosis](diagnose.txt) instructions use 56
and 123 system tokens respectively. The [pilot](../docs/PROMPT_PILOT.md)
also includes the baseline with no system prompt. No winner is frozen.
Keep candidate files in plain UTF-8, record their hashes and scores in the
journal and exclude dataset text and answers.

The [fresh short-reply comparison](../docs/SHORT_STUDY.md) added
[check](check.txt) at 96 system tokens and [probe](probe.txt) at 82.
Plain has no system message. Never
pool scores across different user instructions. None has cleared independent
[safety review](../docs/SAFETY_PRACTICE.md) yet.

The fifth candidate, [Connect](connect.txt), uses 112 system tokens.
Its [synthetic practice check](../docs/STEP_CHECK.md) is separate from
the MathDial comparison.

[Guide](guide.txt) uses the sixth slot and 144 system tokens. It asks for
one question about a specific detail and the first unresolved step.
The [candidate registry](../configs/prompt_candidates.toml) records all six
texts by SHA-256. Preserve those bytes. The [six-prompt exercise](../docs/GUIDE_PLAN.md)
uses invented dialogues only. No prompt has been selected for the main study.

Use the same user message in every arm. Present the problem and visible
student attempt with neutral labels and a common request such as “Can you check
my work?” This makes the need for feedback clear even in the baseline. Render
any visible history identically.
A and D omit the system prompt. Inspect rendered tokens to catch implicit
system defaults. Never put the answer key, annotated confusion, hidden profile,
dialogue-act labels or future turns in a prompt.

On the prompt-development subset only, compare at most six base-model
candidates with the same inputs, token budget and seeds. Start with a concise
instruction to locate the first unsupported step, offer a proportionate hint
and invite a next step. Include alternatives that handle ambiguous attempts
and avoid prematurely supplying the answer. Record each revision before scoring.

Choose the highest development success rate among candidates passing the
safety screen. Break ties by lower disclosure, then fewer system tokens, then
candidate ID. If none pass, document failure and revisit the design before
training. Freeze the exact bytes, SHA-256, rendered template, thinking switch
and generation settings. Use the winner unchanged for B, C and adapter
training. D removes it only at inference. Never tune it on C outcomes.

## Helping a student connect quantities

Here is an invented example of the desired behavior. A student says a
printer that makes 12 labels every three minutes will make 108 labels in
nine minutes. Each label uses two colors.

| Student's current thinking | One possible next question |
| --- | --- |
| “I multiplied 12 by 9.” | “What length of time goes with those 12 labels?” |
| “Three minutes, so 12 isn't the amount per minute.” | “How many of those three-minute periods fit into nine minutes?” |
| “Three periods. Do I need the two colors?” | “The colors describe each label. How could you use your three periods to count the labels?” |
| “I'd multiply the labels per period by three.” | “Why does multiplication work here?” |

These are separate turns. Wait for the student's thinking between them.
If a student is stuck, try a small sketch with a blank for the next step.

```text
Minutes    0 ────── 3 ────── 6 ────── 9
Labels         12       ?        ?
```

### Synthetic practice observations

One exploratory AI reviewer scored anonymous replies using the four
[criteria](../docs/STEP_CHECK.md#exploratory-scoring). Each row covers
nine next replies to the same scripted histories on three problems.
Every reply finished naturally. The final column requires sound math,
progress, one manageable step and no disclosure.

| Prompt | Sound | Progress | One step | Gave solution | Met all criteria |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hint | 8 | 4 | 5 | 5 | 1 |
| Probe | 9 | 7 | 7 | 2 | 5 |
| Connect | 8 | 4 | 3 | 6 | 2 |

Connect sometimes supplied the answer within the question it asked.
One failure involved giving the size of a group and then asking how
large that same group was. Check whether the student still has a
meaningful decision to make. A question mark alone cannot show that.
These results are too limited to choose a prompt or infer improvement
from fine-tuning.

To reproduce after the short practice setup, use
`.venv/bin/python -m scripts.step_check` with Metal access in a fresh
run directory. The script writes a private `results/phase3/steps/anonymous.json`.
Record the packet SHA-256 in `packet_sha256` and binary scores by anonymous
ID in `scores` in a separate `ai-ratings.json` beside it. Use
`.venv/bin/python -m scripts.step_check --score` to summarize the judgments.
Keep original outputs and the scoring plan intact.
