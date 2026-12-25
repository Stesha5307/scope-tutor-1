"""Full-pass planning and weighted teacher contributions. No optimizer."""

from dataclasses import dataclass
from fractions import Fraction

from training.balance import weights
from training.batches import Batch, Turn
from training.loss import loss_from_logits


@dataclass(frozen=True)
class Contribution:
    turn: Turn
    coefficient: Fraction


def window_sizes(n: int, capacity: int) -> tuple[int, ...]:
    """Cover one pass in as few windows as possible, sizes differing by at most one."""
    if any(type(x) is not int or x <= 0 for x in (n, capacity)):
        raise ValueError("positive integer size and capacity required")
    count = (n + capacity - 1) // capacity
    size, extra = divmod(n, count)
    return (size + 1,) * extra + (size,) * (count - extra)


def plan_windows(turns, *, policy, capacity, order=None):
    """Compute global weights once, then reorder the identities and coefficients together."""
    turns = tuple(turns)
    n = len(turns)
    sizes = window_sizes(n, capacity)
    mass = weights(turns, policy)
    indices = tuple(range(n)) if order is None else tuple(order)
    if (len(indices) != n or any(type(i) is not int for i in indices)
            or set(indices) != set(range(n))):
        raise ValueError("order must be a permutation of the eligible indices")
    terms = iter(Contribution(turns[i], len(sizes) * mass[i]) for i in indices)
    return tuple(tuple(next(terms) for _ in range(size)) for size in sizes)


def weighted_arrays(batch: Batch, items):
    """Check identity before creating the tensors. Use only validated batches."""
    items = tuple(items)
    if not items or tuple(item.turn for item in items) != batch.turns:
        raise ValueError("weight order differs from the batch ledger")
    if any(item.turn.excluded or not isinstance(item.coefficient, Fraction)
           or item.coefficient <= 0 for item in items):
        raise ValueError("ineligible turn or invalid coefficient")
    import mlx.core as mx

    tokens, mask = batch.arrays()
    return tokens, mask, mx.array([float(item.coefficient) for item in items], dtype=mx.float32)


def weighted_loss_from_logits(logits, tokens, mask, coefficients):
    """Sum terms within a window. The window count is already in each coefficient."""
    import mlx.core as mx

    n = tokens.shape[0]
    if (not n or tokens.ndim != 2 or logits.shape[0] != n or mask.shape[0] != n
            or coefficients.shape != (n,)):
        raise ValueError("expected one coefficient per masked example")
    # Reuse the verified content-only loss. The proposed microbatch has one row.
    means = mx.stack([loss_from_logits(logits[i:i+1], tokens[i:i+1], mask[i:i+1])
                      for i in range(n)])
    return (means * coefficients).sum()


def weighted_teacher_loss(model, tokens, mask, coefficients):
    """For a custom loop that sums gradients, with no further per-window scaling."""
    scores = model(tokens[:, :-1])
    return weighted_loss_from_logits(scores, tokens, mask, coefficients), mask.sum()
