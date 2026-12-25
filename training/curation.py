"""Exploratory opening edits for a paired, in-memory preview only."""

import re
from dataclasses import dataclass

from training.examples import check_text, teacher_chats
from training.opening_flags import opening_flags

# Recover offsets in the original string. The flagger uses collapsed whitespace.
_ADDRESS = re.compile(
    r"^\s*(?i:hi|hello|hey|dear)(?P<address>,?\s+(?P<name>[^\W\d_]{2,}))(?=\s*(?:[,.!?:]|$))"
)
_BARE = re.compile(r"\s*(?i:hi|hello|hey|dear)[\s,.!?:]*")


@dataclass(frozen=True)
class Opening:
    text: str
    removed: str | None
    general: bool
    bare: bool
    unresolved: bool

    @property
    def withhold(self):
        return self.general or self.bare


def preview_opening(question: str, work: str, text: str) -> Opening:
    for value in (question, work, text):
        check_text(value)
    flags = opening_flags(question, work, text)
    removed = None
    if "name" in flags:
        match = _ADDRESS.match(text)
        if match:
            removed = match["name"]
            text = text[:match.start("address")] + text[match.end("address"):]
    return Opening(text, removed, "general" in flags, bool(_BARE.fullmatch(text)),
                   "name" in flags and removed is None)


def preview_chats(row, system, request):
    """Pair complete causal chats. Withholding applies only to the first target."""
    for depth, original in teacher_chats(row, system, request):
        if depth == 1:
            opening = preview_opening(row["question"], row["student_work"], original[2]["content"])
        edited = [dict(message) for message in original]
        edited[2]["content"] = opening.text
        yield depth, original, edited, opening
