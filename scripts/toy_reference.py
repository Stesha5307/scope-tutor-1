"""Independent NumPy arithmetic for the invented single-projection fixture."""

import math

import numpy as np


_KEYS = ("lora_a", "lora_b")


def _array(value):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("expected finite real values")
    return array.astype(np.float64, copy=False)


def _ids(values, vocab):
    ids = np.asarray(values)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= vocab)):
        raise ValueError("expected a nonempty sequence of in-range integer IDs")
    return ids


def reference_window(embedding, base, a, b, rows, *, scale):
    """Sum weighted teacher means and their derivatives in float64.

    Each row contains preceding IDs, target IDs and the full window coefficient.
    The ID pairs cover only predictions of final teacher content.
    """
    embedding, base, a, b = map(_array, (embedding, base, a, b))
    if (embedding.ndim != 2 or base.shape != embedding.shape or a.ndim != 2
            or a.shape[0] != embedding.shape[1] or b.shape != (a.shape[1], len(base))
            or not a.size or not math.isfinite(scale)):
        raise ValueError("incompatible projection dimensions or scale")
    scale = float(scale)
    grad_a, grad_b = np.zeros_like(a), np.zeros_like(b)
    losses = []
    for previous_ids, target_ids, coefficient in rows:
        previous = _ids(previous_ids, len(embedding))
        labels = _ids(target_ids, len(base))
        coefficient = float(coefficient)
        if (len(previous) != len(labels) or not math.isfinite(coefficient)
                or coefficient <= 0):
            raise ValueError("misaligned targets or invalid contribution")
        x = embedding[previous]
        hidden = x @ a
        scores = x @ base.T + scale * (hidden @ b)
        shifted = scores - scores.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        totals = exponentials.sum(axis=1, keepdims=True)
        positions = np.arange(len(labels))
        nll = np.log(totals[:, 0]) - shifted[positions, labels]
        losses.append(coefficient * float(nll.mean()))

        # d cross-entropy / d scores = softmax(scores) - one_hot(labels).
        residual = exponentials / totals
        residual[positions, labels] -= 1
        residual *= scale * coefficient / len(labels)
        grad_b += hidden.T @ residual
        grad_a += x.T @ (residual @ b.T)
    if not losses or not math.isfinite(loss := math.fsum(losses)):
        raise ValueError("expected a nonempty window with finite loss")
    return loss, {"lora_a": _array(grad_a), "lora_b": _array(grad_b)}


def adamw_step(parameters, gradients, moments, *, learning_rate, betas, eps, weight_decay):
    """Return fresh parameters and moments with decoupled decay and no bias correction."""
    if (set(parameters) != set(_KEYS) or set(gradients) != set(_KEYS)
            or (moments is not None and set(moments) != set(_KEYS))):
        raise ValueError("expected exactly the two adapter matrices")
    lr, decay, eps = map(float, (learning_rate, weight_decay, eps))
    beta1, beta2 = map(float, betas)
    if (not all(math.isfinite(v) and v >= 0 for v in (lr, decay, eps))
            or not (0 <= beta1 < 1 and 0 <= beta2 < 1)):
        raise ValueError("invalid AdamW settings")

    updated, state = {}, {}
    for key in _KEYS:
        param, grad = _array(parameters[key]), _array(gradients[key])
        if moments is None:
            m, v = np.zeros_like(param), np.zeros_like(param)
        else:
            if set(moments[key]) != {"m", "v"}:
                raise ValueError("expected both AdamW moments")
            m, v = _array(moments[key]["m"]), _array(moments[key]["v"])
        if not (param.shape == grad.shape == m.shape == v.shape) or np.any(v < 0):
            raise ValueError("invalid moment or mismatched AdamW shapes")
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * np.square(grad)
        denom = np.sqrt(v) + eps
        if np.any(denom == 0):
            raise ValueError("zero AdamW denominator")
        updated[key] = _array(param * (1 - lr * decay) - lr * m / denom)
        state[key] = {"m": _array(m), "v": _array(v)}
    return updated, state
