# Which reasoning moves do MathDial teachers invite?

## Exploratory plan before opening the sample

Continue the [opening audit](TEACHER_TARGETS.md) ordering. Use training
groups 31–60, skipping the first 30 entirely. Keep one dialogue per group
using the same seeded record choice. No selection based on correctness,
keywords or length. Audit complete histories, including turns that would
exceed the proposed training limit. Preserve the earlier sample separately.

Two AI passes use the same rubric and different shuffled orders. Neither
sees the other's labels, length limits or eligibility while scoring.
Both use the same model family and may share biases. Never enter these
labels into the paused human review. The task describes teacher behavior.
It does not evaluate a model, certify mathematical correctness or estimate
student learning.

## Coding a teacher turn

Read the problem, the visible work and the conversation up to that turn.
Classify the main task the teacher actually invites the student to do.
Use one letter per teacher turn, in order. For multiple tasks use the first
substantive request, ignoring greetings. Classify the invitation even if
the teacher also makes a mistake. Do not infer quality from a question mark.

- **I** Identify a relevant quantity, unit, goal or meaning. Includes asking
  what a specific number or intermediate result represents. Reading off a
  relevant given counts. Computing a new number goes elsewhere.
- **R** Reason about the connection between quantities. Ask why a step
  works, how two quantities relate, which operation to choose or how to
  form an equation. The student must supply the reasoning or strategy.
  Giving the operation and only asking for its value belongs under C.
- **A** Apply the ideas to the original goal or check the overall result.
  Ask the learner to finish solving, combine intermediate results into a
  final answer or check whether the result makes sense. Asking for a
  particular numerical calculation with the operation already given is C.
  Asking for the reason behind a specific step is R.
- **C** Compute or execute a specified step, including an intermediate
  numerical subproblem with a clear procedure. No explicit request for
  the reasoning. Includes an arithmetic instruction even without a question.
- **G** General request to walk through the solution, explain the work,
  try again or check for errors, without a particular mathematical focus.
- **O** Other, including greetings alone, praise, verdicts, answers,
  explanations or hints that invite no particular student task.

For each dialogue separately flag any **unintroduced name in the first
teacher reply**. Count direct address by a personal name absent from the
problem and visible work, ignoring case. Do not count a story character
mentioned while working the problem. Record one short note about the most
important choice or ambiguity. Exclude quotes and personal names from notes.

## Reporting

For each AI pass report counts of turns and of dialogues with at least one
invitation per letter. Prioritize R as a direct measure of requests to
explain or choose a relationship. Also report whether I, R and A occur in
that order across three distinct teacher turns, allowing other turns between.
The sequence is descriptive. A student may already understand a quantity
or finish without prompting. Never use it as an automatic pass rule.

Report first-turn G, first-turn name flags and their overlap. Compare raw
agreement on turn labels and presence of R per dialogue. Report both passes
separately without resolving disagreements by a vote. Use the same 30
dialogues to count how much of this behavior survives the 512 and 1,024
token limits with Connect. Preserve every original turn and keep local
identifiers, transcripts and individual labels out of Git. No training
examples are edited or removed by this analysis.
