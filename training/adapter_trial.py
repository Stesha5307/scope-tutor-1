"""Local Qwen3-4B factory and checkpoint handling for a single exploratory run."""

import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic

from scripts.convert_qwen import verify_conversion
from scripts.fetch_qwen import CONVERTED, ROOT, checksum
from scripts.mathdial import encode
from scripts.smoke_test import STUDY
from training.pilot_guard import PilotStop, run_guarded
from training.qwen_driver import PILOT, QwenDriver, shapes


def inspect_layout(header, index):
    """Cross-check the stored 4-bit projections against the driver's LoRA shapes."""
    expected = shapes(False)
    if (len(header) != 904 or set(header) != set(index)
            or set(index.values()) != {"model.safetensors"}):
        raise PilotStop("unexpected base tensor index")
    for name, (width, rank) in expected.items():
        if not name.endswith(".lora_a"):
            continue
        prefix = name.removesuffix(".lora_a")
        other_rank, rows = expected[prefix + ".lora_b"]
        if rank != other_rank or rank != PILOT["lora_parameters"]["rank"]:
            raise PilotStop("adapter rank mismatch")
        for field, dtype, columns in (("weight", "U32", width // 8),
                                      ("scales", "BF16", width // 64),
                                      ("biases", "BF16", width // 64)):
            tensor = header.get(prefix + "." + field, {})
            if tensor.get("dtype") != dtype or tensor.get("shape") != [rows, columns]:
                raise PilotStop("wrong packed projection shape or dtype")
    return dict(base_tensors=len(header), dtypes=dict(Counter(t["dtype"] for t in header.values())),
                trainable_tensors=len(expected), trainable_values=sum(map(math.prod, expected.values())))


def file_state():
    if CONVERTED.resolve() != CONVERTED:
        raise PilotStop("redirected model directory")
    state = {}
    for path in CONVERTED.iterdir():
        if path.is_symlink() or not path.is_file():
            raise PilotStop("unexpected model file")
        stat = path.stat()
        state[path.name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return state


def verify_local_model():
    """Stream file hashes and read only tensor metadata into Python. No MLX or Hub."""
    state = file_state()
    locked = json.loads((ROOT / "configs/qwen.lock.json").read_bytes())
    info = verify_conversion()
    if info["sha256"] != locked["phase3_conversion_sha256"]:
        raise PilotStop("unrecognized local conversion")
    index = json.loads((CONVERTED / "model.safetensors.index.json").read_bytes())
    with (CONVERTED / "model.safetensors").open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    layout = inspect_layout(header, index["weight_map"])
    if state != file_state():
        raise PilotStop("model files changed during verification")
    return state, layout


def local_model(state):
    """Use the path-only MLX-LM loader for initial load and fresh reload."""
    if file_state() != state:
        raise PilotStop("model files changed after verification")
    from mlx_lm.utils import load_model

    model, config = load_model(CONVERTED, lazy=False, strict=True, trust_remote_code=False)
    if (config["quantization"] != STUDY["model"]["quantization"] or file_state() != state):
        raise PilotStop("conversion changed during load")
    return model


class Trace(list):
    """Persist each observation, including the last one before a resource stop."""

    def __init__(self, handle):
        super().__init__()
        self.handle = handle
        self.start = monotonic()

    def append(self, row):
        row = dict(row, elapsed_s=monotonic() - self.start)
        super().append(row)
        self.handle.write(encode(row))
        self.handle.flush()
        if row["stage"] == "after_update":
            os.fsync(self.handle.fileno())


def execute(batches, factory, guard, destination, events, report):
    """Stage the native checkpoint until verification, telemetry and cleanup all pass."""
    if destination.exists() or destination.is_symlink() or guard.trace:
        raise PilotStop("existing checkpoint or used guard")
    guard.trace = Trace(events)
    started = monotonic()

    def checked_factory():
        if guard.updates:
            guard.check("before_reload")
        return factory()

    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "staging"
        stage.mkdir(mode=0o700)
        driver = QwenDriver(checked_factory, batches, stage)
        try:
            run_guarded(driver.turns, driver, guard)
            if (not driver.saved or (driver.steps, driver.updates) != (32, 4)
                    or len(driver.losses) != 32 or not driver.path.is_file()):
                raise PilotStop("incomplete trial")
        finally:
            elapsed = monotonic() - started
            report.update(steps=driver.steps, updates=driver.updates, guarded_seconds=elapsed,
                          dtypes=getattr(driver, "dtypes", {}), verification=driver.verification,
                          weighted_losses=driver.losses, samples=len(guard.trace),
                          peak_mlx_bytes=max((r["mlx_peak"] for r in guard.trace), default=None),
                          base_digest=getattr(driver, "initial_base", None),
                          initial_adapter_digest=getattr(driver, "initial_adapter", None))
            try:
                driver.close()
            finally:
                report["released"] = driver.model is driver.pending is driver.optimizer is None
        if not report["released"]:
            raise PilotStop("incomplete driver cleanup")
        start = next(r["elapsed_s"] for r in guard.trace if r["stage"] == "before_step")
        end = next(r["elapsed_s"] for r in guard.trace if r["stage"] == "after_update"
                   and r["updates"] == 4)
        report.update(update_loop_s=end - start,
                      sequence_tokens_per_s=sum(t.length for t in driver.turns) / (end - start),
                      teacher_tokens_per_s=sum(t.teacher_tokens for t in driver.turns) / (end - start))
        # MLX-LM's adapter directory convention uses the plural filename.
        weights = stage / "adapters.safetensors"
        driver.path.rename(weights)
        config = {k: PILOT[k] for k in ("fine_tune_type", "num_layers", "lora_parameters")}
        (stage / "adapter_config.json").write_bytes(encode(config))
        files = {p.name: checksum(p) for p in stage.iterdir()}
        if set(files) != {"adapters.safetensors", "adapter_config.json"} or destination.exists():
            raise PilotStop("unexpected staging contents or existing checkpoint")
        stage.rename(destination)
        report["checkpoint"] = dict(name=destination.name, sha256=files)
