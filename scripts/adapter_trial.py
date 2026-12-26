"""Validate the local Probe pilot on CPU by default. No inference or model download."""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from time import monotonic

from scripts import prepare_comparison as preview
from scripts.audit_targets import BASE, setup
from scripts.check_gpu import snapshot
from scripts.data_store import load_development, pinned_receipt
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode
from scripts.short_study import versions
from scripts.smoke_test import STUDY
from training.adapter_trial import execute, local_model, verify_local_model
from training.pilot_guard import Guard, PEAK_LIMIT, PilotStop, RELOAD_TOLERANCE, TARGET
from training.qwen_driver import OPTIMIZER, PILOT

CONFIG = ROOT / "configs/adapter_trial.toml"
OUT = BASE / "adapter-trial"
SOURCES = ("configs/adapter_trial.toml", "scripts/adapter_trial.py", "training/adapter_trial.py",
           "scripts/convert_qwen.py", "scripts/check_teacher_loss.py", "scripts/check_gpu.py",
           "scripts/check_headroom.py", "scripts/length_check.py", "scripts/fetch_qwen.py",
           "scripts/smoke_test.py", "training/pilot_guard.py", "training/pilot_workload.py",
           "training/loss.py", "training/weighted_loss.py", "training/balance.py")


def validate_mode(config, run):
    if run and config["enable_updates"] is not True:
        raise PilotStop("exploratory updates disabled in configs/adapter_trial.toml")
    if (STUDY["status"] != "draft" or STUDY["test_released"] is not False
            or PILOT["train"] is not False or PILOT["seed"] != preview.SEED
            or PILOT["learning_rate"] != OPTIMIZER["learning_rate"]
            or PILOT["weight_decay"] != OPTIMIZER["weight_decay"]
            or (PILOT["microsteps"], PILOT["batch_size"], PILOT["grad_accumulation_steps"],
                PILOT["max_seq_length"], PILOT["num_layers"]) != (32, 1, 8, 512, 8)
            or not PILOT["grad_checkpoint"] or not PILOT["mask_prompt"]
            or PILOT["target"] != "final_teacher_content"):
        raise PilotStop("need the original study and pilot settings")


def verify_preview(config):
    raw = (preview.OUT / "summary.json").read_bytes()
    if digest(raw) != config["preview_sha256"]:
        raise PilotStop("comparison receipt differs")
    receipt = json.loads(raw)
    if (set(receipt["sources"]) != set(preview.SOURCES)
            or any(checksum(ROOT / p) != v for p, v in receipt["sources"].items())
            or receipt["training_seed"] != PILOT["seed"] or receipt["max_length"] != preview.LIMIT
            or receipt["prompt_sha256"] != preview.PROBE or receipt["training_overlap"] != 0
            or receipt["practice_groups"] != 24 or receipt["preview_only"] is not True
            or receipt["train_records"] != pinned_receipt()["files"]["train/records.jsonl"]):
        raise PilotStop("different comparison inputs or sources")
    return receipt


def rebuild(expected):
    """Only read the locked training partition. No practice responses or references."""
    tokenizer, _ = setup()
    prompt = versions()["probe"]
    if digest(prompt.encode()) != preview.PROBE:
        raise PilotStop("provisional prompt changed")
    batches, actual = preview.training_batches(load_development("train"), tokenizer, prompt)
    if encode(actual) != encode(expected):
        raise PilotStop("ordered examples, teacher masks or coverage changed")
    return batches


def metadata(config, receipt):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    diff = git("diff", "--no-ext-diff", "HEAD")
    return dict(
        git_commit=git("rev-parse", "HEAD").decode().strip(),
        tracked_diff_sha256=digest(diff) if diff else None,
        python=platform.python_version(), macos=platform.mac_ver()[0], machine=platform.machine(),
        cpu_count=os.cpu_count(), packages={p: version(p) for p in
            ("mlx", "mlx-lm", "mlx-metal", "transformers", "numpy", "psutil")},
        installed={p: checksum(distribution("mlx-lm").locate_file("mlx_lm/" + p))
                   for p in ("utils.py", "models/qwen3.py", "tuner/utils.py",
                             "tuner/lora.py", "tuner/trainer.py")},
        sources=receipt["sources"] | {p: checksum(ROOT / p) for p in SOURCES},
        model=STUDY["model"], dataset=STUDY["data"], conversion=checksum(ROOT / "models/conversion.json"),
        settings=config, prompt="probe", prompt_sha256=receipt["prompt_sha256"],
        schedule=PILOT | {"training_prompt": "probe", "train": config["enable_updates"]},
        optimizer=OPTIMIZER, training=receipt["training"], coefficient="1/8",
        limits=dict(entry_bytes=TARGET, peak_bytes=PEAK_LIMIT, reload_error=RELOAD_TOLERANCE),
        mlx_enable_tf32=os.environ["MLX_ENABLE_TF32"])


def run_once(run=False):
    os.umask(0o077)
    if "mlx.core" in sys.modules:
        raise PilotStop("start in a fresh Python process before importing MLX")
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    config = tomllib.loads(CONFIG.read_text())
    validate_mode(config, run)
    start = datetime.now(timezone.utc)
    stamp = start.strftime("%Y%m%dT%H%M%S%fZ")
    directory = OUT / stamp
    directory.mkdir(parents=True)
    report = dict(start_utc=start.isoformat(), exploratory=True, check_only=not run,
                  status="incomplete", steps=0, updates=0, checkpoint=None)
    started = monotonic()
    try:
        receipt = verify_preview(config)
        report.update(metadata(config, receipt))
        state, report["layout"] = verify_local_model()
        batches = rebuild(receipt["training"])
        if "mlx.core" in sys.modules:
            raise PilotStop("unexpected MLX initialization in CPU preparation")
        (directory / "inputs.json").write_bytes(encode(report))
        if not run:
            report["status"] = "inputs_verified"
            print("CPU inputs verified. No model load, inference or updates.")
            return
        # Hardware and fresh admission checks belong to this process only.
        if tomllib.loads(CONFIG.read_text()) != config:
            raise PilotStop("trial configuration changed during preparation")
        report["host"] = snapshot()
        import mlx.core as mx

        mx.set_cache_limit(128 * 2**20)
        mx.reset_peak_memory()
        guard = Guard(mx.get_peak_memory)
        destination = ROOT / "checkpoints" / ("probe-trial-" + stamp)
        with (directory / "events.jsonl").open("xb") as events:
            execute(batches, lambda: local_model(state), guard, destination, events, report)
        report["status"] = "verified_adapter"
        print("Exploratory adapter verified", destination.name)
    except BaseException as exc:
        report.update(status="stopped", error_type=type(exc).__name__)
        if isinstance(exc, PilotStop):
            report["reason"] = str(exc)
        raise
    finally:
        report.update(end_utc=datetime.now(timezone.utc).isoformat(), seconds=monotonic() - started,
                      peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        report["artifacts"] = {p.name: checksum(p) for p in directory.iterdir()}
        path = directory / "report.json"
        with path.open("xb") as handle:
            handle.write(encode(report))
        print("Local receipt", stamp, checksum(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="request one four-update trial, requires separate enablement")
    args = parser.parse_args()
    try:
        run_once(args.run)
    except PilotStop as exc:
        parser.exit(2, f"Stopped: {exc}\n")


if __name__ == "__main__":
    main()
