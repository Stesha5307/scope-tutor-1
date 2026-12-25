"""Invented teacher targets for the disposable Qwen3 pilot rehearsal."""

from scripts.audit_targets import REQUEST, check_mask
from scripts.step_check import conditions
from training.batches import Batch, Turn
from training.examples import Example, render, teacher_chats

VOCAB_SIZE = 512
MAX_LENGTH = 512


def _attempt(i):
    """Give each invented problem one selected reply at a predetermined depth."""
    a, b = i + 3, 3 + i % 5
    if i % 4 == 0:
        question = f"There are {a} bags with {b} pears each. How many pears are there?"
        work = f"I added {a} and {b} to get {a + b} pears."
        messages = [f"What does {b} tell us about a bag?", "The pears in one bag.",
                    "How could you draw the bags?", "I could draw one circle per bag.",
                    "What should you put inside each circle?"]
    elif i % 4 == 1:
        question = f"A cyclist travels {a} km per hour for {b} hours. How far does she go?"
        work = f"I think the distance is {a} + {b} = {a + b} km."
        messages = [f"What does the rate of {a} km per hour mean?", "The distance in one hour.",
                    "How many one-hour trips are there?", f"There are {b}.",
                    "How does the distance for one hour relate to the total distance?"]
    elif i % 4 == 2:
        question = f"Split {a * b} cards equally among {a} players. How many does each get?"
        work = f"I subtracted {a} from {a * b} and got {a * b - a} cards."
        messages = [f"What is being shared among the {a} players?", "All the cards.",
                    "What would one round of dealing accomplish?", "Each player gets a card.",
                    "What does the number of complete rounds tell you?"]
    else:
        question = f"A rectangular garden is {a} m long and {b} m wide. What is its area?"
        work = f"I added the sides and got {a + b} m²."
        messages = ["What does a square metre measure?", "A patch of ground.",
                    f"How many such squares fit along the {a} m side?", f"I can fit {a} squares.",
                    "How could you use that row to cover the whole garden?"]
    depth = 1 if i < 16 else 2 if i < 24 else 3
    turns = [{"role": "user" if j % 2 else "assistant", "content": message}
             for j, message in enumerate(messages[:2 * depth - 1])]
    return dict(group_id=f"fixture-group-{i}", record_id=f"fixture-chat-{i}",
                question=question, student_work=work, turns=turns)


def tiny_batches(tokenizer) -> tuple[Batch, ...]:
    """Render first, then remap all examples and padding with one reversible table."""
    system = conditions()["connect"]
    rendered = []
    pad = tokenizer.pad_token_id
    for i in range(32):
        row = _attempt(i)
        depth, chat = list(teacher_chats(row, system, REQUEST))[-1]
        example = render(tokenizer, chat)
        check_mask(example, pad)
        if (len(example.tokens) > MAX_LENGTH or chat[-1] != row["turns"][-1]
                or pad in example.tokens):
            raise ValueError("invalid fixture length, target or padding")
        turn = Turn(row["group_id"], row["record_id"], depth, len(example.tokens),
                    len(example.teacher), False)
        rendered.append((turn, example))

    original = sorted({token for _, x in rendered for token in x.tokens} | {pad})
    if len(original) > VOCAB_SIZE:
        raise ValueError("fixture vocabulary exceeds the synthetic embedding table")
    ids = {token: i for i, token in enumerate(original)}

    def remap(span):
        return tuple(ids[t] for t in span)

    batches = []
    for turn, x in sorted(rendered, key=lambda pair: pair[0].length):
        compact = Example(remap(x.prefix), remap(x.teacher), remap(x.suffix))
        check_mask(compact, ids[pad])
        if tuple(original[t] for t in compact.tokens) != x.tokens:
            raise ValueError("fixture token map changed the conversation")
        batches.append(Batch((turn,), (compact,), ids[pad], MAX_LENGTH))
    return tuple(batches)
