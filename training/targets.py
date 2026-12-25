"""Reference for testing a future MLX loss. No model, data access or optimization."""

from collections.abc import Sequence


def teacher_mask(
    tokens: Sequence[int],
    *,
    prefix: Sequence[int],
    teacher: Sequence[int],
    role: str,
    max_length: int,
) -> list[bool]:
    """Mask for predicting tokens[1:] given tokens[:-1], including any right padding.

    Prefix includes the entire history and the final assistant header. Teacher
    contains only the final response content. Never silently truncate a target.
    """
    if role != "assistant" or not prefix or not teacher:
        raise ValueError("Need context and a non-empty final assistant response")
    if len(tokens) > max_length:
        raise ValueError("Overlong sequence")
    start = len(prefix)
    stop = start + len(teacher)
    if list(tokens[:stop]) != [*prefix, *teacher]:
        raise ValueError("Template or token boundary mismatch")
    return [start <= i < stop for i in range(1, len(tokens))]
