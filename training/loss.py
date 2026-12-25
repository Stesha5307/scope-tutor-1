"""MLX loss for complete causal examples. No trainer or parameter updates."""

from training.examples import collate


def batch_arrays(examples, *, pad_id, max_length):
    import mlx.core as mx

    tokens, masks = collate(examples, pad_id=pad_id, max_length=max_length)
    return mx.array(tokens, dtype=mx.int32), mx.array(masks, dtype=mx.bool_)


def loss_from_logits(logits, tokens, mask):
    """Consume validated batch_arrays output. Give each example equal weight."""
    import mlx.core as mx
    import mlx.nn as nn

    labels = tokens[:, 1:]
    if (logits.ndim != 3 or logits.shape[:2] != labels.shape or mask.shape != labels.shape
            or mask.dtype != mx.bool_):
        raise ValueError("expected one boolean for every shifted prediction")
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), labels)
    totals = mx.where(mask, ce, 0.0).sum(axis=1)
    return (totals / mask.sum(axis=1)).mean()


def teacher_loss(model, tokens, mask):
    """MLX-LM loss callback for batches from batch_arrays, never offset pairs."""
    return loss_from_logits(model(tokens[:, :-1]), tokens, mask), mask.sum()
