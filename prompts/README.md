# Prompt development

No prompt has been optimized or frozen yet. Version candidates as plain UTF-8
files here. Keep their search history, hashes, development scores and reasons
for rejection in the journal. Exclude dataset text and answers.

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
