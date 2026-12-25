"""Offline Metal verification using invented messages. No optimizer or weight writes."""

import json
import math
import os
import resource
from datetime import datetime, timezone

from scripts.audit_targets import BASE, REQUEST, setup
from scripts.check_gpu import snapshot
from scripts.convert_qwen import verify_conversion
from scripts.fetch_qwen import CONVERTED, ROOT, checksum
from scripts.mathdial import encode
from scripts.smoke_test import STUDY
from training.examples import teacher_chats, render
from training.loss import batch_arrays, loss_from_logits, teacher_loss

PILOT = STUDY["pilot"]
LIMIT = PILOT["max_seq_length"]
TOLERANCE = 1e-5


def fixtures(tokenizer, system):
    # Same string in the submission, first teacher reply and later user turn.
    row = dict(question="How much is half of 12?", student_work="Why", group_id="g",
               record_id="r", turns=[
                   {"role": "assistant", "content": "Why"},
                   {"role": "user", "content": "Why"},
                   {"role": "assistant", "content": "How does ½ relate to two equal parts?"},
               ])
    examples = [render(tokenizer, chat) for _, chat in teacher_chats(row, system, REQUEST)]
    if (len(examples[0].teacher) != 1 or len(examples[1].teacher) <= 1
            or len(examples[0].tokens) >= len(examples[1].tokens)):
        raise ValueError("expected unequal lengths and a one-token teacher target")
    return examples


def negative_log_probability(values, label):
    high = max(values)
    return high - values[label] + math.log(math.fsum(math.exp(x - high) for x in values))


def check_gradient(examples, pad_id):
    """Differentiate fixed fixture logits only. A compact vocabulary keeps the test small."""
    import mlx.core as mx

    tokens, mask = batch_arrays(examples, pad_id=pad_id, max_length=LIMIT)
    ids = sorted({t for x in examples for t in x.tokens} | {pad_id})
    index = {v: i for i, v in enumerate(ids)}
    small = mx.array([[index[t] for t in row] for row in tokens.tolist()])
    b, steps = mask.shape
    scores = mx.arange(b * steps * len(ids)).reshape(b, steps, len(ids))
    logits = ((scores * 7) % 31).astype(mx.float32) / 8 - 2
    value, grad = mx.value_and_grad(lambda z: loss_from_logits(z, small, mask))(logits)
    mx.eval(value, grad)
    values, grads = logits.tolist(), grad.tolist()
    means = []
    maximum_error = 0.0
    active = masked = 0
    for i, x in enumerate(examples):
        losses = []
        for pos, (v, g) in enumerate(zip(values[i], grads[i], strict=True)):
            offset = pos + 1 - len(x.prefix)
            if not 0 <= offset < len(x.teacher):
                if any(derivative != 0 for derivative in g):
                    raise ValueError("nonzero gradient outside teacher content")
                masked += 1
                continue
            label = index[x.teacher[offset]]
            losses.append(negative_log_probability(v, label))
            normalizer = math.fsum(math.exp(y) for y in v)
            if not g[label] < 0:
                raise ValueError("teacher target has no learning signal")
            for j, entry in enumerate(g):
                expected = (math.exp(v[j]) / normalizer - int(j == label)) / (b * len(x.teacher))
                if not math.isfinite(entry):
                    raise ValueError("non-finite derivative")
                maximum_error = max(maximum_error, abs(entry - expected))
            active += 1
        means.append(math.fsum(losses) / len(losses))
    error = abs(value.item() - math.fsum(means) / b)
    if (not math.isfinite(error) or error > TOLERANCE or maximum_error > TOLERANCE
            or active != mask.sum().item() or not masked):
        raise ValueError("masked loss or gradient differs from the reference")
    return {"fixture_loss_error": error, "gradient_max_error": maximum_error,
            "masked_positions_with_zero_gradient": masked, "teacher_positions": active,
            "padding_tokens": int((tokens == pad_id).sum().item()), "vocabulary": len(ids)}


def expected_shapes():
    shapes = {}
    for layer in range(28, 36):
        for proj, width in (("q_proj", 4096), ("v_proj", 1024)):
            prefix = f"model.layers.{layer}.self_attn.{proj}"
            shapes[f"{prefix}.lora_a"] = (2560, 8)
            shapes[f"{prefix}.lora_b"] = (8, width)
    return shapes


def attach_inert_adapters(model):
    """Confirm the exact trainable set and retain all base parameter objects."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    original = dict(tree_flatten(model.parameters()))
    if tree_flatten(model.trainable_parameters()):
        raise ValueError("base model still has trainable parameters")
    mx.random.seed(PILOT["seed"])
    linear_to_lora_layers(model, num_layers=PILOT["num_layers"], config=PILOT["lora_parameters"])
    model.eval()
    trainable = dict(tree_flatten(model.trainable_parameters()))
    actual = {k: tuple(v.shape) for k, v in trainable.items()}
    if actual != expected_shapes():
        raise ValueError("adapter names or dimensions differ from the design")
    if any(mx.any(v != 0).item() for k, v in trainable.items() if k.endswith("lora_b")):
        raise ValueError("nonzero initial adapter")
    base = {k.replace(".linear.", "."): v for k, v in tree_flatten(model.parameters())
            if k not in trainable}
    if base.keys() != original.keys() or any(v is not base[k] for k, v in original.items()):
        raise ValueError("base tensor replaced during adapter attachment")
    return {"shapes": actual, "trainable_count": sum(v.size for v in trainable.values()),
            "original_tensors_preserved": len(original)}


def check_model(example, pad_id):
    """Compare a synthetic first reply on the same checkpoint before and after wrapping."""
    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(str(CONVERTED), trust_remote_code=False,
                    tokenizer_config={"local_files_only": True, "trust_remote_code": False})
    model.eval()
    tokens, mask = batch_arrays([example], pad_id=pad_id, max_length=LIMIT)
    base = model(tokens[:, :-1])
    mx.eval(base)
    record = attach_inert_adapters(model)
    wrapped = model(tokens[:, :-1])
    difference = mx.max(mx.abs(wrapped.astype(mx.float32) - base.astype(mx.float32))).item()
    if difference != 0:
        raise ValueError("zero-initialized adapters changed the logits")
    # Exercise the actual callback and independently index the target in full-vocabulary logits.
    loss, count = teacher_loss(model, tokens, mask)
    expected = negative_log_probability(base[0, len(example.prefix) - 1].tolist(), example.teacher[0])
    error = abs(loss.item() - expected)
    if count.item() != 1 or not math.isfinite(error) or error > TOLERANCE:
        raise ValueError("full-vocabulary teacher loss mismatch")
    return dict(record, logit_max_difference=difference, full_vocab_loss_error=error,
                vocabulary=base.shape[-1])


def main():
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    checkpoint = verify_conversion()
    if checkpoint["sha256"] != json.loads((ROOT / "configs/qwen.lock.json").read_bytes())[
            "phase3_conversion_sha256"]:
        raise ValueError("different model conversion")
    tok, prompts = setup()
    examples = fixtures(tok, prompts["hint"])
    host = snapshot()
    import mlx.core as mx

    mx.set_cache_limit(128 * 1024**2)
    mx.reset_peak_memory()
    checks = check_gradient(examples, tok.pad_token_id)
    print("Synthetic gradient check passed", checks, flush=True)
    adapter = check_model(examples[0], tok.pad_token_id)
    mx.synchronize(mx.gpu)
    record = {
        "host": host, "end_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {p: checksum(ROOT / p) for p in (
            "scripts/check_teacher_loss.py", "scripts/audit_targets.py", "training/examples.py",
            "training/targets.py", "training/loss.py", "configs/study.toml",
            "configs/qwen.lock.json", "uv.lock", "prompts/hint.txt", "models/conversion.json")},
        "synthetic_only": True, "optimizer_updates": 0, "adapter_seed": PILOT["seed"],
        "tolerance": TOLERANCE, "fixture": checks, "model": adapter,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / ("loss-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("xb") as out:
        out.write(encode(record))
    print(path.name, checksum(path))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
