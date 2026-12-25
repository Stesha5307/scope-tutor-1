"""Causal training examples for Qwen3 with a checked final-content boundary."""

from dataclasses import dataclass

from scripts.prompt_inputs import FORBIDDEN, user_message
from training.targets import teacher_mask


def check_text(text):
    if (not isinstance(text, str) or not text.strip() or FORBIDDEN.search(text)
            or "<tool" in text or "</tool" in text):
        raise ValueError("missing content or reserved message marker")


def teacher_chats(row, system, request):
    """Yield as soon as a teacher turn arrives, without reading later turns."""
    if set(row) != {"group_id", "record_id", "question", "student_work", "turns"}:
        raise ValueError("expected a training record with no grading fields")
    check_text(system)
    check_text(request)
    first = user_message(row) + "\n" + request
    check_text(first)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
    depth = 0
    for i, turn in enumerate(row["turns"]):
        role = "user" if i % 2 else "assistant"
        if set(turn) != {"role", "content"} or turn["role"] != role:
            raise ValueError("unexpected turn metadata or role")
        check_text(turn["content"])
        messages.append({"role": role, "content": turn["content"]})
        if role == "assistant":
            depth += 1
            yield depth, [dict(m) for m in messages]
    if not depth:
        raise ValueError("no teacher turn")


@dataclass(frozen=True)
class Example:
    prefix: tuple[int, ...]
    teacher: tuple[int, ...]
    suffix: tuple[int, ...]

    @property
    def tokens(self):
        return self.prefix + self.teacher + self.suffix


def render(tokenizer, chat):
    """Compare generation and completed-chat tokenization, including template controls."""
    if len(chat) < 3 or len(chat) % 2 == 0:
        raise ValueError("expected system, user and final assistant")
    for i, message in enumerate(chat):
        role = "system" if not i else "user" if i % 2 else "assistant"
        if set(message) != {"role", "content"} or message["role"] != role:
            raise ValueError("unexpected chat sequence")
        check_text(message["content"])

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    def apply(messages, generate):
        return tuple(tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False, enable_thinking=False,
            add_generation_prompt=generate,
        ))

    # Earlier assistant turns have no thinking block in Qwen3's history.
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                       for m in chat[:-1])
    expected += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix = apply(chat[:-1], True)
    if prefix != encode(expected):
        raise ValueError("generation prefix differs from the explicit role sequence")
    text = chat[-1]["content"]
    content = encode(text)
    if not content or set(content).intersection(tokenizer.all_special_ids):
        raise ValueError("empty or reserved target IDs")
    example = Example(prefix, content, encode("<|im_end|>\n"))
    if example.tokens != apply(chat, False):
        raise ValueError("chat boundary or suffix differs from the token spans")
    if tokenizer.decode(list(content), clean_up_tokenization_spaces=False) != text:
        raise ValueError("teacher content does not round-trip")
    return example


def collate(examples, *, pad_id, max_length):
    """Right pad to the longest complete sequence and shift the mask once."""
    if not examples:
        raise ValueError("empty batch")
    width = max(len(x.tokens) for x in examples)
    if width > max_length:
        raise ValueError("overlong example, use the exclusion ledger before batching")
    tokens, masks = [], []
    for x in examples:
        if not x.suffix or pad_id in x.tokens:
            raise ValueError("missing template suffix or embedded padding")
        row = list(x.tokens) + [pad_id] * (width - len(x.tokens))
        mask = teacher_mask(row, prefix=x.prefix, teacher=x.teacher, role="assistant",
                            max_length=max_length)
        if sum(mask) != len(x.teacher) or not any(mask):
            raise ValueError("invalid supervision count")
        tokens.append(row)
        masks.append(mask)
    return tokens, masks
