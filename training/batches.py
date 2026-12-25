"""One lazy pass over caller-supplied training records in their given order."""

from dataclasses import dataclass, field

from training.examples import Example, collate, render, teacher_chats
from training.loss import batch_arrays


@dataclass(frozen=True)
class Turn:
    group_id: str
    record_id: str
    depth: int
    length: int
    teacher_tokens: int
    excluded: bool


@dataclass(frozen=True)
class Batch:
    """Keep local audit identifiers separate from model inputs."""

    turns: tuple[Turn, ...] = field(repr=False)
    _examples: tuple[Example, ...] = field(repr=False)
    _pad_id: int
    _max_length: int

    def collate(self):
        return collate(self._examples, pad_id=self._pad_id, max_length=self._max_length)

    def arrays(self):
        return batch_arrays(self._examples, pad_id=self._pad_id, max_length=self._max_length)


def iter_batches(records, tokenizer, *, system, request, batch_size, max_length, audit):
    """Audit each rendered turn, skipping only those that exceed max_length.

    Supply records from load_development("train") and a callback such as
    ledger.append. The ledger covers just the consumed portion on early exit.
    The last batch may contain fewer than batch_size examples.
    """
    if any(type(n) is not int or n <= 0 for n in (batch_size, max_length)):
        raise ValueError("batch size and length must be positive integers")
    if not callable(audit):
        raise TypeError("expected an audit callback")
    pad_id = tokenizer.pad_token_id
    if type(pad_id) is not int or pad_id < 0:
        raise ValueError("expected a padding token ID")

    turns, examples = [], []
    for row in records:
        for depth, chat in teacher_chats(row, system, request):
            example = render(tokenizer, chat)
            length = len(example.tokens)
            turn = Turn(row["group_id"], row["record_id"], depth, length,
                        len(example.teacher), length > max_length)
            audit(turn)
            if turn.excluded:
                continue
            turns.append(turn)
            examples.append(example)
            if len(examples) == batch_size:
                yield Batch(tuple(turns), tuple(examples), pad_id, max_length)
                turns, examples = [], []
    if examples:
        yield Batch(tuple(turns), tuple(examples), pad_id, max_length)
