"""Exercise the guarded adapter loop on random two-layer Qwen3 fixtures only."""

import argparse
import os
import resource
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from importlib.metadata import distribution
from pathlib import Path

from scripts.audit_targets import BASE, setup
from scripts.check_gpu import snapshot
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode, key
from scripts.pilot_fixtures import tiny_batches
from training.pilot_guard import Guard, PilotStop, run_tiny_fixture
from training.qwen_driver import OPTIMIZER, PILOT, QwenDriver

ARCH = dict(model_type="qwen3", hidden_size=128, num_hidden_layers=2,
            intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
            head_dim=64, vocab_size=512, max_position_embeddings=512,
            rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True)


def make_fixture():
    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs

    model = Model(ModelArgs(**ARCH))
    nn.quantize(model, group_size=64, bits=4, mode="affine")
    return model


def fixture_guard(stop_at):
    """Only host readings and their clock are synthetic. Measure actual MLX peak."""
    import mlx.core as mx

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def wait(delta):
        nonlocal now
        now += timedelta(seconds=delta)

    def read():
        wait(0.01)
        return dict(utc=now.isoformat(), total_bytes=24 * 2**30, available_estimate=12 * 2**30,
                    swap_used=0, swap_total=0, pressure_code=4 if guard.steps == stop_at else 1)

    def peak():
        used = mx.get_peak_memory()
        if used > 128 * 2**20:
            raise RuntimeError("tiny fixture exceeded its own MLX budget")
        return used

    guard = Guard(peak, read=read, clock=lambda: now, wait=wait)
    return guard


def exercise(batches, stop_at, report):
    from mlx_lm.models.qwen3 import TransformerBlock

    original_call = TransformerBlock.__call__
    guard = fixture_guard(stop_at)
    with tempfile.TemporaryDirectory(dir=BASE) as directory:
        driver = QwenDriver(make_fixture, batches, Path(directory), fixture=True)
        trace = {"injected_stop_after": stop_at, "synthetic_host_trace": guard.trace}
        report["exercises"].append(trace)
        started = time.monotonic()
        try:
            run_tiny_fixture(driver.turns, driver, guard)
            if stop_at is not None or not driver.saved or (driver.steps, driver.updates) != (32, 4):
                raise AssertionError("unexpected completion")
            trace["status"] = "completed"
        except PilotStop as exc:
            if (stop_at != 12 or str(exc) != "critical memory pressure"
                    or (driver.steps, driver.updates) != (12, 1)
                    or driver.pending is None or driver.saved or driver.path.exists()):
                raise
            trace["status"] = "expected stop"
            trace["reason"] = str(exc)
        finally:
            driver.close()
            trace.update(seconds=time.monotonic() - started, steps=driver.steps, updates=driver.updates,
                         saved=driver.saved, verification=driver.verification,
                         dtypes=getattr(driver, "dtypes", {}), losses=driver.losses,
                         released=driver.model is driver.pending is driver.optimizer is None,
                         checkpoint_method_restored=TransformerBlock.__call__ is original_call)
        if not trace["released"] or not trace["checkpoint_method_restored"]:
            raise AssertionError("fixture cleanup failed")
    if Path(directory).exists():
        raise AssertionError("temporary checkpoint directory still present")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if "mlx.core" in sys.modules or PILOT["train"] is not False or PILOT["seed"] != 41:
        raise RuntimeError("launch this fixture in a fresh process with training disabled")
    os.umask(0o077)
    os.environ["MLX_ENABLE_TF32"] = "0"
    tokenizer, _ = setup()
    batches = tiny_batches(tokenizer)
    host = snapshot()
    import mlx.core as mx

    mx.set_cache_limit(32 * 2**20)
    mx.reset_peak_memory()
    out = BASE / "qwen-loop"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "fixture_only": True, "qwen_4b_updates": 0, "actual_host": host, "seed": PILOT["seed"],
        "MLX_ENABLE_TF32": os.environ["MLX_ENABLE_TF32"], "architecture": ARCH,
        "lora": PILOT["lora_parameters"], "optimizer": OPTIMIZER,
        "teacher_tokens": sum(b.turns[0].teacher_tokens for b in batches),
        "sequence_tokens": sum(b.turns[0].length for b in batches),
        "ordered_inputs": key([b.collate() for b in batches]), "exercises": [],
        "sources": {p: checksum(ROOT / p) for p in (
            "docs/QWEN_LOOP_PLAN.md", "scripts/check_qwen_loop.py", "scripts/pilot_fixtures.py",
            "scripts/audit_targets.py", "scripts/check_teacher_loss.py", "scripts/check_gpu.py",
            "scripts/step_check.py", "scripts/short_study.py", "scripts/prompt_inputs.py",
            "prompts/connect.txt", "configs/study.toml", "configs/qwen.lock.json", "uv.lock",
            "training/pilot_guard.py", "training/pilot_workload.py", "training/qwen_driver.py",
            "training/batches.py", "training/examples.py", "training/loss.py",
            "training/weighted_loss.py", "training/targets.py")},
        "installed": {p: checksum(distribution("mlx-lm").locate_file("mlx_lm/" + p))
                      for p in ("models/qwen3.py", "tuner/trainer.py", "tuner/utils.py", "tuner/lora.py")},
    }
    try:
        exercise(batches, 12, report)
        exercise(batches, None, report)
        stopped, completed = report["exercises"]
        if stopped["losses"] != completed["losses"][:12]:
            raise AssertionError("simulated interruption changed the preceding trajectory")
        report["checks_digest"] = key([{k: v for k, v in r.items()
                                        if k not in ("synthetic_host_trace", "seconds")}
                                       for r in report["exercises"]])
    except BaseException as exc:
        report["failure_type"] = type(exc).__name__
        raise
    finally:
        report.update(end_utc=datetime.now(timezone.utc).isoformat(), mlx_peak_bytes=mx.get_peak_memory(),
                      peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        path = out / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        with path.open("xb") as handle:
            handle.write(encode(report))
        print(path.name, checksum(path), flush=True)
    print("Toy transformer only", report["checks_digest"], completed["verification"])


if __name__ == "__main__":
    main()
