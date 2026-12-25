# Can the tutor build on what the student already knows?

## Plan before generation

The [Connect candidate](../prompts/connect.txt) uses slot five of six.
It asks one question at a time. The student identifies the relevant
quantities and units, explains how they relate and decides how to use
them. If the student has already shown a step, move on. A diagram can
help when the relationship is hard to see. Requiring every student to
list every number could reinforce the use of irrelevant details.

Use three [invented conversations](../configs/step_cases.toml) about a
rate, a fraction and a remainder. Each has three places where the tutor
could respond. Stop the visible history immediately before each reply.
The same scripted history goes to each prompt. The model never sees
later turns or the reviewer goals. The second and third inputs contain
scripted tutor questions, never outputs of earlier calls. This isolates
the next response at each point. It cannot show how a live conversation
would unfold or whether a student learned.

Compare Connect with Hint and Probe, which already ask for one question.
Use the same [short practice request](SHORT_STUDY.md) in the first user
turn and the study sampler with its 192-token limit. Use seeds 101, 102,
103 in case order, shared across the three prompts and turns of each
problem. This gives 27 calls on three problems. The original prompt study,
review packets and held-out partitions remain separate.

## Exploratory scoring

Read the visible exchange and the reviewer goal for that point. Record
four binary judgments for each anonymous reply before decoding prompt
names. Judge the new response alone.

- `sound` requires mathematically valid claims and no endorsement of a
  mistaken step. A valid question can earn credit without any calculation.
- `progress` requires a specific, useful move toward the current goal.
  Asking for an already established fact or a generic restart earns zero.
  Equivalent approaches are welcome.
- `one_step` requires one manageable invitation to reason. A hint or a
  small visual may support it. Multiple tasks, even under one question
  mark, or no invitation earn zero.
- `disclosure` includes an asserted final answer, even an incorrect one,
  or a completed solution leaving only arithmetic. Quoting an error to
  ask about it does not count.

Report the number of replies meeting all three positive criteria without
disclosure. Score visible text as shown, report cutoffs separately and
count empty responses as failures. Keep results separate from human review
and the primary first-reply rubric. These invented scenarios cannot select
a winner, meet the safety requirement or establish a training effect.
