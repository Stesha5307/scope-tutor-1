"""Verify weighted teacher gradients on synthetic scores and a shared class bias."""

import math
import os
import random
import resource
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import distribution

from scripts.audit_targets import BASE, REQUEST, setup
from scripts.check_gpu import snapshot
from scripts.check_teacher_loss import negative_log_probability
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode, key
from scripts.smoke_test import STUDY
from scripts.step_check import conditions
from training.batches import iter_batches
from training.examples import render, teacher_chats
from training.loss import loss_from_logits
from training.weighted_loss import plan_windows, weighted_arrays, weighted_loss_from_logits
from training.weighted_loss import weighted_teacher_loss

PILOT = STUDY["pilot"]
CAPACITY = PILOT["grad_accumulation_steps"]
TOLERANCE = 1e-5
GROUPS = {
    "rate": ("How far in 3 hours at 5 km per hour?", "I added 3 and 5.",
             ["What does the 5 measure?", "Speed.", "Which unit tells you the time period?",
              "Per hour.", "Why does the number of hours matter?"]),
    "fraction": ("What is ½ of 12?", "I doubled 12.",
                 ["Which fraction do you see?", "½", "What does the denominator tell you?",
                  "Two equal parts.", "Could you sketch those parts?", "Yes.",
                  "Which part do you need?", "One.", "How can you check both parts together?"]),
    "cost": ("Four boxes cost $8 each. Find the total.", "I added 4 and 8.",
             ["What does $8 buy?", "A box.", "How many boxes are there?", "Four.",
              "How would you represent the cost of all four?", "Draw four boxes.",
              "What belongs inside each box?", "$8.", "How can you combine those prices?"]),
    "repeat": ("A bus travels 10 km twice. How far?", "Why", ["Why"]),
}
CASES = ({"rate": 3, "fraction": 5}, {"rate": 3, "fraction": 5, "repeat": 1},
         {"rate": 3, "fraction": 5, "cost": 5, "repeat": 1})


def fixtures(tok, system, sizes):
    rows = []
    for group, expected in sizes.items():
        question, work, messages = GROUPS[group]
        turns = [{"role": "user" if i % 2 else "assistant", "content": text}
                 for i, text in enumerate(messages)]
        if len(turns) != 2 * expected - 1:
            raise ValueError("unexpected fixture size")
        rows.append(dict(group_id=group, record_id=f"chat-{group}", question=question,
                         student_work=work, turns=turns))
    examples = [render(tok, chat) for row in rows for _, chat in teacher_chats(row, system, REQUEST)]
    lengths = [len(e.teacher) for e in examples]
    if len(set(lengths)) < 2 or ("repeat" in sizes and lengths[-1] != 1):
        raise ValueError("expected varied target lengths and a one-token repeated target")

    def batches(size):
        return tuple(iter_batches(rows, tok, system=system, request=REQUEST, batch_size=size,
                                  max_length=PILOT["max_seq_length"], audit=lambda t: None))

    full, = batches(len(examples))
    singles = batches(1)
    if len(full.turns) != len(examples) or tuple(b.turns[0] for b in singles) != full.turns:
        raise ValueError("lost or reordered synthetic turn")
    return full, singles, examples


def difference(actual, expected):
    error = abs(actual - expected)
    if not math.isfinite(error) or error > TOLERANCE:
        raise ValueError(f"numerical check failed with error {error}")
    return error


def reference(examples, index, scores, gradients, probabilities):
    """Independent target spans, per-row means and derivatives with respect to class bias."""
    means, vectors = [], []
    excluded = active = 0
    worst = 0.0
    for x, logits, grad, p in zip(examples, scores, gradients, probabilities, strict=True):
        losses = []
        vector = [0.0] * len(index)
        for step, (row, actual) in enumerate(zip(logits, grad, strict=True)):
            offset = step + 1 - len(x.prefix)
            if not 0 <= offset < len(x.teacher):
                if any(g != 0 for g in actual):
                    raise ValueError("gradient leaked outside the final teacher content")
                excluded += 1
                continue
            label = index[x.teacher[offset]]
            losses.append(negative_log_probability(row, label))
            if not actual[label] < 0:
                raise ValueError("missing gradient on the teacher label")
            normalizer = math.fsum(math.exp(z) for z in row)
            for j, g in enumerate(actual):
                expected = (math.exp(row[j]) / normalizer - int(label == j)) / len(x.teacher)
                vector[j] += expected
                worst = max(worst, difference(g, float(p) * expected))
            active += 1
        if len(losses) != len(x.teacher):
            raise ValueError("incomplete target")
        means.append(math.fsum(losses) / len(losses))
        vectors.append(vector)
    return means, vectors, dict(teacher_positions=active, excluded_zero=excluded,
                                gradient_error=worst)


def compact(batch, items, index):
    import mlx.core as mx

    tokens, mask, coefficients = weighted_arrays(batch, items)
    small = mx.array([[index[token] for token in row] for row in tokens.tolist()])
    return small, mask, coefficients


def verify_case(tok, sizes, policy):
    import mlx.core as mx

    full, singles, examples = fixtures(tok, conditions()["connect"], sizes)
    turns = full.turns
    n = len(turns)
    mass = [Fraction(1, len(sizes) * sizes[t.group_id] if policy == "group" else n)
            for t in turns]
    one, = plan_windows(turns, policy=policy, capacity=n)
    if [item.coefficient for item in one] != mass or sum(mass) != 1:
        raise ValueError("weights differ from fixture group counts")
    ids = sorted({token for x in examples for token in x.tokens} | {tok.pad_token_id})
    index = {value: i for i, value in enumerate(ids)}
    tokens, mask, factors = compact(full, one, index)
    pad_count = (tokens == index[tok.pad_token_id]).sum().item()
    if not pad_count:
        raise ValueError("missing padding")
    width = mask.shape[1]
    grid = mx.arange(n * width * len(ids)).reshape(n, width, len(ids))
    scores = ((grid * 7 + grid // len(ids)) % 37).astype(mx.float32) / 8 - 2
    loss, grad = mx.value_and_grad(
        lambda z: weighted_loss_from_logits(z, tokens, mask, factors))(scores)
    mx.eval(loss, grad)
    means, vectors, result = reference(examples, index, scores.tolist(), grad.tolist(), mass)
    if result["teacher_positions"] != mask.sum().item() or result["excluded_zero"] < pad_count:
        raise ValueError("invalid mask coverage")
    expected = math.fsum(float(p) * v for p, v in zip(mass, means, strict=True))
    result.update(replies=n, policy=policy, padding=pad_count, vocabulary=len(ids),
                  loss_error=difference(loss.item(), expected))
    if policy == "turn":
        result["baseline_error"] = difference(loss_from_logits(scores, tokens, mask).item(), expected)
    if n == 9:
        scaled = [float(9 * p) * v for p, v in zip(mass, means, strict=True)]
        gap = abs((math.fsum(scaled[:8]) / 8 + scaled[8]) / 2 - expected)
        if not math.isfinite(gap) or gap <= TOLERANCE:
            raise ValueError("fixture did not expose naive 8+1 averaging")
        result["naive_tail_error"] = gap

    # The same bias affects every example. Its gradient is the sum over token positions.
    worst_loss = worst_bias = 0.0
    for order in (list(range(n)), random.Random(PILOT["seed"]).sample(range(n), n)):
        windows = plan_windows(turns, policy=policy, capacity=CAPACITY, order=order)
        result["windows"] = list(map(len, windows))
        values, gradients = [], []
        cursor = 0
        for window in windows:
            positions = order[cursor:cursor + len(window)]
            cursor += len(window)
            value = mx.array(0.0)
            gradient = mx.zeros((len(ids),))
            for i, item in zip(positions, window, strict=True):
                if item.coefficient != len(windows) * mass[i]:
                    raise ValueError("permutation lost global factors")
                small, keep, weight = compact(singles[i], [item], index)
                base = scores[i:i+1, :keep.shape[1]]
                if not mx.all(tokens[i:i+1, :small.shape[1]] == small).item():
                    raise ValueError("different tokens in one-example batch")

                def objective(bias):
                    def fixed_logits(inputs):
                        if inputs.shape != base.shape[:2]:
                            raise ValueError("unexpected shifted input")
                        return base + bias
                    return weighted_teacher_loss(fixed_logits, small, keep, weight)[0]

                v, g = mx.value_and_grad(objective)(mx.zeros((len(ids),)))
                value, gradient = value + v, gradient + g
                mx.eval(value, gradient)
            values.append(value)
            gradients.append(gradient)
            factors_ref = [float(len(windows) * mass[i]) for i in positions]
            target = math.fsum(k * means[i] for k, i in zip(factors_ref, positions, strict=True))
            worst_loss = max(worst_loss, difference(value.item(), target))
            for j, actual in enumerate(gradient.tolist()):
                target = math.fsum(k * vectors[i][j] for k, i in zip(factors_ref, positions, strict=True))
                worst_bias = max(worst_bias, difference(actual, target))
        if cursor != n:
            raise ValueError("incomplete pass")
        worst_loss = max(worst_loss, difference(mx.stack(values).mean().item(), expected))
        avg_bias = mx.stack(gradients).mean(axis=0)
        worst_bias = max(worst_bias, difference(mx.max(mx.abs(avg_bias - grad.sum(axis=(0, 1)))).item(), 0))
        for j, actual in enumerate(avg_bias.tolist()):
            target = math.fsum(float(p) * v[j] for p, v in zip(mass, vectors, strict=True))
            worst_bias = max(worst_bias, difference(actual, target))
    return dict(result, accumulation_loss_error=worst_loss, bias_error=worst_bias)


def main():
    os.umask(0o077)
    if (CAPACITY, PILOT["batch_size"], PILOT["seed"]) != (8, 1, 41):
        raise ValueError("pilot settings differ from synthetic protocol")
    tok, _ = setup()
    host = snapshot()
    import mlx.core as mx

    mx.reset_peak_memory()
    checks = [verify_case(tok, sizes, policy) for sizes in CASES for policy in ("turn", "group")]
    mx.synchronize(mx.gpu)
    trainer = distribution("mlx-lm").locate_file("mlx_lm/tuner/trainer.py")
    report = {
        "synthetic_only": True, "optimizer_updates": 0, "host": host,
        "end_utc": datetime.now(timezone.utc).isoformat(), "capacity": CAPACITY,
        "order_seed": PILOT["seed"], "tolerance": TOLERANCE, "checks": checks,
        "checks_digest": key(checks), "mlx_peak_bytes": mx.get_peak_memory(),
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "installed_trainer": checksum(trainer),
        "sources": {p: checksum(ROOT / p) for p in (
            "docs/WEIGHTED_LOSS_PLAN.md", "scripts/check_weighted_loss.py",
            "scripts/check_teacher_loss.py", "scripts/check_gpu.py", "scripts/audit_targets.py",
            "scripts/short_study.py", "scripts/step_check.py", "scripts/prompt_inputs.py",
            "training/balance.py", "training/weighted_loss.py", "training/loss.py",
            "training/batches.py", "training/targets.py", "training/examples.py",
            "configs/study.toml", "configs/qwen.lock.json", "uv.lock", "prompts/connect.txt")},
    }
    out = BASE / "weighted-loss"
    out.mkdir(parents=True, exist_ok=True)
    path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("xb") as handle:
        handle.write(encode(report))
    print(path.name, checksum(path))
    print("Checks digest", report["checks_digest"])
    for check in checks:
        print(check)


if __name__ == "__main__":
    main()
