"""Deterministic length coverage for a 32-example resource check."""

from scripts.mathdial import key
from training.batches import Turn


_COUNT = 32
_LIMIT = 512


def choose(turns, *, seed=41) -> tuple[Turn, ...]:
    """Spread complete replies over length ranks, prioritizing the longest.

    Each group contributes at most once. If a target rank is unavailable,
    prefer the higher rank at equal distance. The shortest target can move
    when its group has already been chosen.
    """
    if type(seed) is not int:
        raise ValueError("expected an integer seed")
    population = tuple(turns)
    groups = {}
    seen = set()
    for t in population:
        if (not isinstance(t, Turn) or t.excluded is not False
                or any(not isinstance(s, str) or not s.strip() for s in (t.group_id, t.record_id))
                or any(type(n) is not int or n <= 0 for n in (t.depth, t.length, t.teacher_tokens))
                or t.length > _LIMIT or t.teacher_tokens >= t.length):
            raise ValueError("expected an eligible teacher reply within 512 tokens")
        if ((t.record_id, t.depth) in seen
                or groups.setdefault(t.record_id, t.group_id) != t.group_id):
            raise ValueError("duplicate reply or conversation spanning multiple groups")
        seen.add((t.record_id, t.depth))
    if len(set(groups.values())) < _COUNT:
        raise ValueError("resource check requires at least 32 distinct problem groups")

    ranked = sorted(population, key=lambda t: (
        t.length, key(seed, "resource-pilot", t.group_id, t.record_id, t.depth)))
    used, selected = set(), []
    for j in reversed(range(_COUNT)):
        target = j * (len(ranked) - 1) // (_COUNT - 1)
        candidates = (i for i, t in enumerate(ranked) if t.group_id not in used)
        rank = min(candidates, key=lambda i: (abs(i - target), -i))
        selected.append(rank)
        used.add(ranked[rank].group_id)
    return tuple(ranked[i] for i in sorted(selected))
