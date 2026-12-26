"""One offline paired comparison on the original practice questions. No test or update path."""

import argparse
import gc
import json
import os
import resource
import sys
import tomllib
from datetime import datetime, timezone

from scripts import adapter_trial, prepare_comparison as preview
from scripts.audit_targets import BASE, setup
from scripts.check_gpu import snapshot
from scripts.data_store import pinned_receipt
from scripts.fetch_qwen import CONVERTED, ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.run_prompt_pilot import BASE as PRACTICE, POLICY, generate, planned_cases
from scripts.short_study import render_ids, versions
from training.adapter_trial import local_model, verify_local_model
from training.pilot_guard import Guard, PilotStop
from training.qwen_driver import _flat, _frozen, fingerprint

TRIAL = "20261226T010837861329Z"
REPORT = "3792687ae8f7afd23be4fe986790345c2c3ffbda9e4f4b10f581f837aff72f08"
OUT = BASE / ("paired-" + TRIAL)
ADAPTER = ROOT / "checkpoints" / ("probe-trial-" + TRIAL)
ORDER_SEED = 314159
ARMS = ("B", "C")


def verified_trial():
    raw = (adapter_trial.OUT / TRIAL / "report.json").read_bytes()
    if digest(raw) != REPORT:
        raise ValueError("different trial receipt")
    report = json.loads(raw)
    cfg = tomllib.loads(adapter_trial.CONFIG.read_text())
    verify = report["verification"]
    if (cfg["enable_updates"] is not False or report["settings"] != cfg | {"enable_updates": True}
            or report["status"] != "verified_adapter" or report["check_only"] or not report["released"]
            or (report["steps"], report["updates"]) != (32, 4)
            or not verify["base_preserved"] or not verify["exact_adapter_reload"]
            or verify["probe_error"] > 1e-5 or report["prompt_sha256"] != preview.PROBE):
        raise ValueError("unverified exploratory checkpoint or training still enabled")
    files = report["checkpoint"]
    if (files["name"] != ADAPTER.name or ADAPTER.resolve() != ADAPTER
            or set(files["sha256"]) != {"adapter_config.json", "adapters.safetensors"}
            or {p.name for p in ADAPTER.iterdir()} != set(files["sha256"])
            or any((ADAPTER / p).is_symlink() or checksum(ADAPTER / p) != h
                   for p, h in files["sha256"].items())):
        raise ValueError("trial files changed")
    receipt = adapter_trial.verify_preview(cfg)
    if (report["training"] != receipt["training"] or
            receipt["practice_records"] != pinned_receipt()["files"]["prompt/records.jsonl"]):
        raise ValueError("trial and comparison preview differ")
    return report, receipt


def practice():
    audit = PRACTICE / "input-audit.json"
    if checksum(audit) != "286bfe75e72bec7d611d689368289ff63de07911fa2d4504a9e4cf1e9192b46d":
        raise ValueError("changed practice audit")
    return planned_cases(json.loads(audit.read_bytes()))


def paired_inputs(receipt):
    tokenizer, _ = setup()
    planned = practice()
    prompt = versions()["probe"]
    inputs = [(n, seed, tuple(render_ids(tokenizer, row, prompt))) for n, row, seed in planned]
    if (len(inputs) != 24 or len({r["group_id"] for _, r, _ in planned}) != 24
            or key(inputs) != receipt["paired_inputs"] or digest(prompt.encode()) != preview.PROBE):
        raise ValueError("practice inputs, order, seed or prompt changed")
    return inputs


def blocks(inputs):
    order = sorted(inputs, key=lambda row: key(ORDER_SEED, "comparison-order", row[0]))
    return [("B", order[:12]), ("C", order), ("B", order[12:])]


def verify_rows(rows, inputs):
    ordered = [(n, arm, seed, ids) for arm, group in blocks(inputs) for n, seed, ids in group]
    if len(ordered) != 48 or len({r[:2] for r in ordered}) != 48:
        raise ValueError("need 24 distinct paired cases")
    for row, (n, arm, seed, ids) in zip(rows, ordered, strict=True):
        if ((row["case"], row["condition"], row["seed"]) != (n, arm, seed)
                or row["input_digest"] != key(ids) or row["prompt_tokens"] != len(ids)
                or row["finish"] not in ("stop", "length", "failed")
                or not isinstance(row["text"], str)
                or (row["finish"] == "failed" and row["text"])):
            raise ValueError("different case, seed, input, order or finish")


def load_arm(name, state, trial):
    from mlx_lm.tuner.utils import load_adapters

    model = local_model(state)
    model.freeze()
    if name == "C":
        load_adapters(model, str(ADAPTER))
        actual = fingerprint(_flat(model.trainable_parameters()))
        if actual != trial["verification"]["adapter_digest"]:
            raise ValueError("different adapter tensors")
    if fingerprint(_frozen(model)) != trial["base_digest"]:
        raise ValueError("different frozen tensors")
    model.eval()
    return model


def run(inputs, trial, state):
    host = snapshot()
    import mlx.core as mx
    from mlx_lm.utils import load_tokenizer

    mx.set_cache_limit(128 * 2**20)
    mx.reset_peak_memory()
    tokenizer = load_tokenizer(CONVERTED, {"local_files_only": True, "trust_remote_code": False},
                               eos_token_ids=[151645, 151643])
    if set(tokenizer.eos_token_ids) != {151645, 151643}:
        raise ValueError("changed stop policy")
    peak = 0

    def high_water():
        nonlocal peak
        # The shared generator resets the per-call MLX peak.
        peak = max(peak, mx.get_peak_memory())
        return peak

    guard = Guard(high_water)
    # Generation has no optimizer or accumulated gradients. Monitor live pressure,
    # swap growth and MLX peak separately from the completed training entry test.
    guard.check("inference_start")
    OUT.mkdir()
    manifest = dict(trial=REPORT, paired_inputs=key(inputs), host=host, protocol=preview.PROBE,
                    sampler=POLICY, order_seed=ORDER_SEED, tf32=os.environ["MLX_ENABLE_TF32"],
                    script=checksum(ROOT / "scripts/run_adapter_comparison.py"),
                    scorer=checksum(ROOT / "scripts/score_adapter_comparison.py"),
                    rubric=checksum(ROOT / "evaluation/README.md"))
    (OUT / "manifest.json").write_bytes(encode(manifest))
    rows = []
    path = OUT / "responses.jsonl"
    status = "incomplete"
    try:
        with path.open("xb") as handle:
            for arm, group in blocks(inputs):
                guard.check("before_load")
                model = load_arm(arm, state, trial)
                mx.synchronize(mx.gpu)
                guard.check("loaded")
                for n, seed, ids in group:
                    mx.clear_cache()
                    guard.check("before_response")
                    try:
                        reply = generate(model, tokenizer, list(ids), seed, POLICY["max_tokens"])
                    except Exception as error:
                        reply = dict(seed=seed, input_digest=key(ids), prompt_tokens=len(ids),
                                     text="", finish="failed", error=type(error).__name__)
                    row = dict(reply, case=n, condition=arm)
                    handle.write(encode(row))
                    handle.flush()
                    rows.append(row)
                    guard.check("after_response")
                del model
                gc.collect()
                mx.synchronize(mx.gpu)
                mx.clear_cache()
        verify_rows(rows, inputs)
        status = "complete"
    finally:
        summary = dict(status=status, calls=len(rows), utc_end=datetime.now(timezone.utc).isoformat(),
                       trace=guard.trace, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       mlx_peak_bytes=peak, manifest_sha256=checksum(OUT / "manifest.json"),
                       responses_sha256=checksum(path) if path.exists() else None)
        (OUT / "summary.json").write_bytes(encode(summary))
    print("Verified matched calls", len(rows), "response SHA-256", checksum(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.generate and OUT.exists():
        raise FileExistsError("preserve existing comparison")
    if "mlx.core" in sys.modules:
        raise RuntimeError("use a fresh process")
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    trial, receipt = verified_trial()
    inputs = paired_inputs(receipt)
    print("Verified practice inputs", len(inputs), key(inputs), flush=True)
    if args.generate:
        state, _ = verify_local_model()
        try:
            run(inputs, trial, state)
        except PilotStop as exc:
            parser.exit(2, f"Stopped: {exc}\n")


if __name__ == "__main__":
    main()
