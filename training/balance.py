"""Exact full-pass objective weights. No training, tokens, labels or file I/O."""

from collections import Counter
from fractions import Fraction

from training.batches import Turn

OPENING_SHARE = {"third": Fraction(1, 3), "half": Fraction(1, 2)}
POLICIES = ("turn", "group", "dialogue", *OPENING_SHARE)


def weights(turns: tuple[Turn, ...], policy: str) -> tuple[Fraction, ...]:
    """Return one positive weight per eligible reply in the caller's order."""
    if policy not in POLICIES or not turns:
        raise ValueError("expected a supported policy and eligible turns")
    groups = {}
    seen = set()
    per_group, per_dialogue = Counter(), Counter()
    for turn in turns:
        group, record, depth = turn.group_id, turn.record_id, turn.depth
        if (turn.excluded is not False or not group or not record
                or type(depth) is not int or depth < 1):
            raise ValueError("expected an eligible turn with IDs and positive depth")
        if (record, depth) in seen or groups.setdefault(record, group) != group:
            raise ValueError("duplicate turn or dialogue shared across groups")
        seen.add((record, depth))
        per_group[group] += 1
        per_dialogue[record] += 1
    if any((record, 1) not in seen for record in groups):
        raise ValueError("each dialogue requires its first reply")

    dialogues = Counter(groups.values())
    equal_group = Fraction(1, len(dialogues))

    def weight(turn):
        if policy == "turn":
            return Fraction(1, len(turns))
        if policy == "group":
            return equal_group / per_group[turn.group_id]
        total = equal_group / dialogues[turn.group_id]
        size = per_dialogue[turn.record_id]
        if policy == "dialogue" or size == 1:
            return total / size
        share = OPENING_SHARE[policy]
        return total * (share if turn.depth == 1 else (1 - share) / (size - 1))

    result = tuple(weight(turn) for turn in turns)
    if sum(result) != 1 or min(result) <= 0:
        raise ValueError("invalid objective weights")
    return result
