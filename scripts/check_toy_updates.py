"""Four-step optimizer rehearsal on one disposable layer and invented examples."""

import argparse
import os
import random
import resource
import sys
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.audit_targets import BASE, setup
from scripts.check_gpu import snapshot
from scripts.check_weighted_loss import CAPACITY, CASES, PILOT, compact, fixtures
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.step_check import conditions
from scripts.toy_reference import adamw_step, reference_window
from training.weighted_loss import plan_windows, weighted_teacher_loss

SEED = PILOT["seed"]
VOCAB, WIDTH = 256, 64
LORA = PILOT["lora_parameters"]
ADAM = dict(learning_rate=PILOT["learning_rate"], betas=[0.9, 0.999],
            eps=1e-8, weight_decay=PILOT["weight_decay"])
ADAPTER = {"lora_a": (WIDTH, 8), "lora_b": (8, VOCAB)}
FROZEN = {"linear.weight", "linear.scales", "linear.biases"}


def error(actual, expected, limit=1e-6):
    x, y = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("missing or incompatible tensor")
    delta = float(np.max(np.abs(x - y)))
    if not np.isfinite(delta) or delta > limit:
        raise ValueError(f"maximum absolute error {delta} exceeds {limit}")
    return delta


def compare(actual, expected, limit=1e-6):
    if set(actual) != set(expected) or not expected:
        raise ValueError("tensor keys differ")
    return max(error(actual[k], expected[k], limit) for k in expected)


def flat(tree):
    from mlx.utils import tree_flatten

    return dict(tree_flatten(tree))


def fingerprint(tensors):
    return key({k: (str(v.dtype), tuple(v.shape), digest(np.asarray(v).tobytes()))
                for k, v in tensors.items()})


def base_hash(layer):
    params = flat(layer.parameters())
    if set(params) != FROZEN | set(ADAPTER):
        raise ValueError("unexpected frozen or adapter keys")
    return fingerprint({k: params[k] for k in FROZEN})


def fresh():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.lora import LoRALinear

    mx.random.seed(SEED)
    base = nn.QuantizedLinear(WIDTH, VOCAB, bias=False, group_size=64, bits=4, mode="affine")
    layer = LoRALinear.from_base(base, r=LORA["rank"], scale=LORA["scale"], dropout=LORA["dropout"])
    layer.train()
    mx.eval(layer.parameters())
    if {k: tuple(v.shape) for k, v in flat(layer.trainable_parameters()).items()} != ADAPTER:
        raise ValueError("unexpected trainable tensors")
    return layer, optim.AdamW(**ADAM, bias_correction=False)


def schedule(turns, policy):
    """Use complete shuffled passes to exercise exact and uneven update boundaries."""
    groups = {8: (8,), 9: (5, 4)}[len(turns)]
    for epoch in range(4 // len(groups)):
        order = random.Random(SEED + epoch).sample(range(len(turns)), len(turns))
        windows = plan_windows(turns, policy=policy, capacity=CAPACITY, order=order)
        if (tuple(map(len, windows)) != groups
                or [i.turn for w in windows for i in w] != [turns[j] for j in order]):
            raise ValueError("incorrect boundaries or shuffled turn assignment")
        yield from windows


def reference_rows(window, sizes, policy, examples, index):
    """Use known counts and positions without the MLX mask or computed coefficients."""
    n = sum(sizes.values())
    for item in window:
        turn = item.turn
        denominator = n if policy == "turn" else len(sizes) * sizes[turn.group_id]
        factor = Fraction(1 if n == 8 else 2, denominator)
        if item.coefficient != factor:
            raise ValueError("unexpected contribution weight")
        x = examples[turn]
        previous = x.prefix[-1:] + x.teacher[:-1]
        yield [index[t] for t in previous], [index[t] for t in x.teacher], factor


def take_step(layer, optimizer, features, window, batches, index):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map

    def objective(tokens, mask, scales):
        return weighted_teacher_loss(lambda ids: layer(features[ids]), tokens, mask, scales)

    evaluate = nn.value_and_grad(layer, objective)
    loss = 0.0
    gradients = None
    for item in window:
        args = compact(batches[item.turn], (item,), index)
        (value, count), grad = evaluate(*args)
        gradients = grad if gradients is None else tree_map(lambda a, b: a + b, gradients, grad)
        mx.eval(value, count, gradients)
        if count.item() != item.turn.teacher_tokens or not np.isfinite(value.item()):
            raise ValueError("unexpected supervision or nonfinite loss")
        loss += value.item()
    actual = flat(gradients)
    if set(actual) != set(ADAPTER) or any(not np.isfinite(np.asarray(v)).all() for v in actual.values()):
        raise ValueError("unexpected or nonfinite gradients")
    optimizer.update(layer, gradients)
    mx.eval(layer.parameters(), optimizer.state)
    return loss, actual


def reload_toy(layer, optimizer, features):
    """Round-trip via local safetensors into newly initialized objects."""
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    other, new_optimizer = fresh()
    if base_hash(other) != base_hash(layer):
        raise ValueError("recreated base differs")
    with TemporaryDirectory(dir=BASE) as directory:
        def restore(name, tensors):
            path = Path(directory) / f"{name}.safetensors"
            mx.save_safetensors(path, tensors)
            restored = mx.load(path)
            if fingerprint(restored) != fingerprint(tensors):
                raise ValueError("checkpoint tensor mismatch")
            return tree_unflatten(restored)
        other.update(restore("adapter", flat(layer.trainable_parameters())))
        if optimizer is not None:
            new_optimizer.state = restore("optimizer", flat(optimizer.state))
        mx.eval(other.parameters(), new_optimizer.state)
    if fingerprint(flat(other.parameters())) != fingerprint(flat(layer.parameters())):
        raise ValueError("layer changed at reload")
    error(other(features), layer(features), limit=0)
    return other, new_optimizer


def simulate(tok, sizes, policy):
    import mlx.core as mx

    full, singles, rendered = fixtures(tok, conditions()["connect"], sizes)
    turns = full.turns
    examples = dict(zip(turns, rendered, strict=True))
    batches = dict(zip(turns, singles, strict=True))
    ids = sorted({token for x in rendered for token in x.tokens} | {tok.pad_token_id})
    if len(ids) > VOCAB:
        raise ValueError("synthetic vocabulary too small")
    index = {token: i for i, token in enumerate(ids)}
    table = np.random.default_rng(SEED).uniform(-0.25, 0.25, (VOCAB, WIDTH)).astype(np.float32)
    features = mx.array(table)
    layer, optimizer = fresh()
    base = layer.linear
    dense = np.asarray(mx.dequantize(base.weight, base.scales, base.biases, group_size=64,
                                     bits=4, mode="affine")).copy()
    frozen = base_hash(layer)
    original = {k: np.asarray(v).copy() for k, v in flat(layer.trainable_parameters()).items()}
    dense64 = table.astype(np.float64) @ dense.astype(np.float64).T
    projection = {
        "quantized": float(np.max(np.abs(np.asarray(base(features)) - dense64))),
        "dense": float(np.max(np.abs(np.asarray(features @ mx.array(dense).T) - dense64))),
    }
    print("Maximum frozen projection errors", projection, flush=True)
    if np.any(original["lora_b"]):
        raise ValueError("adapter must start inactive")
    error(layer(features), base(features), 0)
    params, state = original, None
    checks = []
    for step, window in enumerate(schedule(turns, policy), 1):
        expected_loss, expected_grad = reference_window(
            table, dense, params["lora_a"], params["lora_b"],
            reference_rows(window, sizes, policy, examples, index), scale=LORA["scale"])
        params, state = adamw_step(params, expected_grad, state, **ADAM)
        actual_loss, grad = take_step(layer, optimizer, features, window, batches, index)
        if optimizer.step.item() != step or base_hash(layer) != frozen:
            raise ValueError("wrong update count or frozen tensor change")
        actual = flat(layer.trainable_parameters())
        differences = {k: float(np.max(np.abs(np.asarray(actual[k]) - original[k]))) for k in ADAPTER}
        if (step == 1 and (differences["lora_a"] or not differences["lora_b"])
                or step == 4 and not all(differences.values())):
            raise ValueError("unexpected adapter movement")
        result = {
            "step": step, "microsteps": len(window),
            "loss_error": error(actual_loss, expected_loss, 1e-5),
            "gradient_error": compare(grad, expected_grad, 1e-5),
            "adapter_error": compare(actual, params),
            "moment_error": max(compare(optimizer.state[k], state[k]) for k in ADAPTER),
            "adapter_change": differences,
        }
        if step == 2:
            resumed, resumed_opt = reload_toy(layer, optimizer, features)
            compare(flat(resumed_opt.state), flat(optimizer.state), 0)
        if step > 2:
            take_step(resumed, resumed_opt, features, window, batches, index)
            if resumed_opt.step.item() != step or base_hash(resumed) != frozen:
                raise ValueError("bad resume step or frozen base change")
            result["resume_error"] = max(
                compare(flat(resumed.trainable_parameters()), actual),
                compare(flat(resumed_opt.state), flat(optimizer.state)),
                error(resumed(features), layer(features)))
        checks.append(result)
    if len(checks) != 4 or not np.array_equal(np.asarray(features), table):
        raise ValueError("missing steps or changed token features")
    final, _ = reload_toy(layer, None, features)
    return {"policy": policy, "sizes": sizes, "base_digest": frozen, "steps": checks,
            "projection_error": projection,
            "final_adapter_digest": fingerprint(flat(final.trainable_parameters())),
            "exact_midpoint_reload": True, "exact_final_reload": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-precision", action="store_true",
                        help="Reproduce the initial Metal control, which may fail the tolerance.")
    args = parser.parse_args()
    if "mlx.core" in sys.modules:
        raise RuntimeError("run this check in a fresh process before importing MLX")
    if args.default_precision:
        os.environ.pop("MLX_ENABLE_TF32", None)
    else:
        os.environ["MLX_ENABLE_TF32"] = "0"
    os.umask(0o077)
    if ((SEED, CAPACITY, PILOT["batch_size"], PILOT["microsteps"]) != (41, 8, 1, 32)
            or (PILOT["optimizer"], ADAM["learning_rate"], ADAM["weight_decay"]) != ("adamw", 5e-5, 0)
            or (LORA["rank"], LORA["scale"], LORA["dropout"]) != (8, 2, 0)):
        raise ValueError("pilot settings differ from the planned simulation")
    tok, _ = setup()
    host = snapshot()
    import mlx.core as mx

    mx.set_cache_limit(64 * 1024**2)
    mx.reset_peak_memory()
    out = BASE / "toy-updates"
    out.mkdir(parents=True, exist_ok=True)
    checks = [simulate(tok, sizes, policy) for sizes in CASES[:2] for policy in ("turn", "group")]
    mx.synchronize(mx.gpu)
    if len({c["final_adapter_digest"] for c in checks}) != 4:
        raise ValueError("training conditions yielded identical toy adapters")
    report = {
        "synthetic_only": True, "host": host, "end_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "numpy": np.__version__, "checks": checks, "checks_digest": key(checks),
        "MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32"),
        "optimizer": dict(**ADAM, bias_correction=False), "lora": LORA,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "installed": {name: checksum(distribution(package).locate_file(name))
                      for package, name in (("mlx-lm", "mlx_lm/tuner/lora.py"),
                                            ("mlx", "mlx/optimizers/optimizers.py"),
                                            ("mlx", "mlx/nn/layers/quantized.py"))},
        "sources": {p: checksum(ROOT / p) for p in (
            "docs/TOY_UPDATE_PLAN.md", "scripts/check_toy_updates.py", "scripts/toy_reference.py",
            "scripts/check_weighted_loss.py", "scripts/check_gpu.py", "scripts/audit_targets.py",
            "scripts/short_study.py", "scripts/step_check.py", "scripts/prompt_inputs.py",
            "training/balance.py", "training/weighted_loss.py", "training/loss.py",
            "training/batches.py", "training/targets.py", "training/examples.py",
            "configs/study.toml", "configs/qwen.lock.json", "uv.lock", "prompts/connect.txt")},
    }
    path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("xb") as handle:
        handle.write(encode(report))
    print(path.name, checksum(path))
    print("Checks digest", report["checks_digest"])
    for check in checks:
        print(check["policy"], [s["microsteps"] for s in check["steps"]],
              {k: max(s.get(k, 0) for s in check["steps"])
               for k in ("loss_error", "gradient_error", "adapter_error", "moment_error", "resume_error")})


if __name__ == "__main__":
    main()
