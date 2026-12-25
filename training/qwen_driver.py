"""MLX callbacks for the bounded Qwen3 pilot. No data reader or checkpoint loader."""

import gc
import hashlib
import math
import weakref
from fractions import Fraction

import numpy as np

from scripts.check_teacher_loss import expected_shapes
from scripts.mathdial import key
from scripts.smoke_test import STUDY
from training.pilot_guard import PilotStop
from training.weighted_loss import weighted_arrays, weighted_teacher_loss

PILOT = STUDY["pilot"]
OPTIMIZER = dict(learning_rate=5e-5, betas=[0.9, 0.999], eps=1e-8,
                 weight_decay=0.0, bias_correction=False)


def shapes(fixture):
    if not fixture:
        return expected_shapes()
    result = {}
    for i in range(2):
        for name, output in (("q_proj", 128), ("v_proj", 64)):
            prefix = f"model.layers.{i}.self_attn.{name}"
            result[prefix + ".lora_a"] = (128, 8)
            result[prefix + ".lora_b"] = (8, output)
    return result


def validate_batches(batches, vocab):
    """Bind one audited complete example to each scheduled position."""
    if len(batches) != 32:
        raise PilotStop("expected 32 pilot batches")
    turns = []
    for batch in batches:
        if len(batch.turns) != 1:
            raise PilotStop("only single-example pilot batches are supported")
        turn, = batch.turns
        (ids,), (mask,) = batch.collate()
        if (turn.excluded or not 0 < turn.length == len(ids) <= 512
                or not 0 < turn.teacher_tokens == sum(mask)
                or min(ids) < 0 or max(ids) >= vocab):
            raise PilotStop("batch and turn metadata differ")
        turns.append(turn)
    if len({t.group_id for t in turns}) != len(turns):
        raise PilotStop("duplicate group in pilot")
    return tuple(turns)


def _flat(tree):
    from mlx.utils import tree_flatten

    return dict(tree_flatten(tree))


def fingerprint(tensors):
    """Hash one contiguous tensor at a time, including BF16 and packed 4-bit storage."""
    import mlx.core as mx

    def entry(value):
        raw = np.asarray(mx.contiguous(value).view(mx.uint8))
        return (str(value.dtype), tuple(value.shape), hashlib.sha256(raw).hexdigest())

    return key({k: entry(v) for k, v in tensors.items()})


def _finite(tree):
    import mlx.core as mx

    values = _flat(tree)
    return bool(values) and mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in values.values()])).item()


def _quantization(model):
    import mlx.nn as nn

    modules = {name.replace(".linear", ""): (m.bits, m.group_size, m.mode)
               for name, m in model.named_modules()
               if isinstance(m, (nn.QuantizedEmbedding, nn.QuantizedLinear))}
    if len(modules) != 1 + 7 * len(model.layers) or set(modules.values()) != {(4, 64, "affine")}:
        raise PilotStop("unexpected Qwen quantization")
    return modules


def _frozen(model):
    trainable = _flat(model.trainable_parameters())
    return {name.replace(".linear.", "."): value
            for name, value in _flat(model.parameters()).items() if name not in trainable}


class QwenDriver:
    """Own one isolated model at a time. Use a fresh factory and close on every exit."""

    def __init__(self, factory, batches, directory, *, fixture=False):
        self.factory, self.batches = factory, tuple(batches)
        self.fixture = fixture
        self.turns = validate_batches(self.batches, 512 if fixture else 151936)
        self.path = directory / "adapter.safetensors"
        self.model = self.optimizer = self.pending = self._restore = None
        self.steps = self.updates = 0
        self.losses = []
        self.saved = False
        self.verification = {}

    def _new_model(self):
        import mlx.core as mx
        from mlx_lm.tuner.utils import linear_to_lora_layers

        mx.random.seed(PILOT["seed"])
        model = self.factory()
        if (model.model_type != "qwen3" or len(model.layers) != (2 if self.fixture else 36)
                or model.args.vocab_size != (512 if self.fixture else 151936)):
            raise PilotStop("unexpected Qwen architecture")
        model.freeze()
        if _flat(model.trainable_parameters()):
            raise PilotStop("base is trainable")
        original = _flat(model.parameters())
        quantization = _quantization(model)
        mx.random.seed(PILOT["seed"])
        linear_to_lora_layers(model, num_layers=2 if self.fixture else 8,
                              config=PILOT["lora_parameters"])
        frozen = _frozen(model)
        adapter = _flat(model.trainable_parameters())
        if (frozen.keys() != original.keys() or any(frozen[k] is not v for k, v in original.items())
                or quantization != _quantization(model)
                or {k: tuple(v.shape) for k, v in adapter.items()} != shapes(self.fixture)
                or not _finite(adapter)
                or any(mx.any(v != 0).item() for k, v in adapter.items() if k.endswith(".lora_b"))):
            raise PilotStop("incorrect adapter or altered base at attachment")
        mx.eval(model.parameters())
        return model

    def load(self):
        import mlx.optimizers as optim
        from mlx_lm.tuner.trainer import grad_checkpoint

        if self.model is not None or self.steps or self.path.exists():
            raise PilotStop("driver or checkpoint already used")
        self.model = self._new_model()
        self.quantization = _quantization(self.model)
        base = _frozen(self.model)
        self.initial_base = fingerprint(base)
        trainable = _flat(self.model.trainable_parameters())
        self.initial_adapter = fingerprint(trainable)
        self.dtypes = {"frozen": sorted({str(v.dtype) for v in base.values()}),
                       "adapter": sorted({str(v.dtype) for v in trainable.values()})}
        layer = self.model.layers[0]
        self._restore = (type(layer), type(layer).__call__)
        grad_checkpoint(layer)
        self.model.train()
        self.optimizer = optim.AdamW(**OPTIMIZER)
        return len(trainable), sum(v.size for v in trainable.values()), len(base)

    def accumulate(self, item):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_map

        if (self.model is None or self.steps >= 32 or self.steps >= (self.updates + 1) * 8
                or item.turn != self.turns[self.steps] or item.coefficient != Fraction(1, 8)):
            raise PilotStop("out-of-order contribution or incorrect scale")
        args = weighted_arrays(self.batches[self.steps], [item])
        (loss, count), gradients = nn.value_and_grad(self.model, weighted_teacher_loss)(self.model, *args)
        if set(_flat(gradients)) != set(shapes(self.fixture)):
            raise PilotStop("unexpected gradient keys")
        self.pending = (gradients if self.pending is None else
                        tree_map(lambda x, y: x + y, self.pending, gradients))
        mx.eval(loss, count, self.pending)
        ok = _finite(self.pending)
        mx.synchronize(mx.gpu)
        self.steps += 1
        if ok and math.isfinite(loss.item()):
            self.losses.append(loss.item())
        return loss.item(), count.item(), ok

    def update(self):
        import mlx.core as mx

        if (self.pending is None or self.steps != 8 * (self.updates + 1)
                or self.updates >= 4 or len(self.losses) != self.steps):
            raise PilotStop("incomplete or invalid accumulation window")
        self.optimizer.update(self.model, self.pending)
        self.pending = None
        mx.eval(self.model.trainable_parameters(), self.optimizer.state)
        valid = _finite(self.model.trainable_parameters()), _finite(self.optimizer.state)
        mx.synchronize(mx.gpu)
        self.updates += 1
        return self.optimizer.step.item(), *valid

    def close(self):
        """Undo class-wide checkpointing and release gradients, moments and model."""
        import mlx.core as mx

        if self._restore is not None:
            cls, original = self._restore
            cls.__call__ = original
            self._restore = None
        self.pending = self.model = self.optimizer = None
        gc.collect()
        mx.synchronize(mx.gpu)
        mx.clear_cache()

    def _probe(self):
        """Last-position scores on a fixed prefix, with no target or padding."""
        import mlx.core as mx

        self.model.eval()
        (ids,), (mask,) = self.batches[0].collate()
        prefix = ids[:mask.index(True) + 1]
        output = self.model(mx.array([prefix], dtype=mx.int32))[0, -1].astype(mx.float32)
        mx.eval(output)
        if not mx.all(mx.isfinite(output)).item():
            raise PilotStop("nonfinite probe scores")
        return np.asarray(output).copy()

    def verify(self):
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if self.updates != 4 or self.steps != 32 or self.pending is not None or self.saved:
            raise PilotStop("refusing to save an unfinished or repeated run")
        adapter = _flat(self.model.trainable_parameters())
        final = fingerprint(adapter)
        if (fingerprint(_frozen(self.model)) != self.initial_base
                or _quantization(self.model) != self.quantization or final == self.initial_adapter):
            raise PilotStop("base changed or adapter did not change")
        before = self._probe()
        mx.save_safetensors(self.path, adapter)
        self.saved = True
        previous = weakref.ref(self.model)
        del adapter
        self.close()
        if previous() is not None:
            raise PilotStop("prior model still resident during reload")
        self.model = self._new_model()
        if fingerprint(_frozen(self.model)) != self.initial_base:
            raise PilotStop("recreated base differs")
        restored = mx.load(self.path)
        if set(restored) != set(shapes(self.fixture)) or fingerprint(restored) != final:
            raise PilotStop("saved adapter keys, shapes, dtypes or contents changed")
        self.model.update(tree_unflatten(restored))
        after = self._probe()
        frozen_ok = (fingerprint(_frozen(self.model)) == self.initial_base
                     and _quantization(self.model) == self.quantization)
        exact = fingerprint(_flat(self.model.trainable_parameters())) == final
        delta = float(np.max(np.abs(before - after)))
        self.verification = {"adapter_digest": final, "base_preserved": frozen_ok,
                             "exact_adapter_reload": exact, "probe_error": delta}
        return frozen_ok, exact, delta
