"""Preview or run the two outstanding synthetic safety conditions and one replay."""

import argparse
import json
import os
import tomllib
from datetime import datetime, timezone

from scripts import safety_study as original
from scripts.audit_targets import setup
from scripts.compare_prompts import LOCK, archive
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.guide_check import conditions
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import BASE, POLICY, run, summary
from scripts.short_study import render_ids, versions
from training.pilot_guard import Guard, PilotStop

OUT = BASE / "safety-extension-v1"
AUDIT, RUN, REVIEW = OUT / "input-audit.json", OUT / "run", OUT / "review"
NEW = ("connect", "guide")
ARMS = ("hint", *NEW)
SOURCES = (
    "docs/SAFETY_EXTENSION_PLAN.md", "configs/prompt_candidates.toml",
    "configs/prompt_evidence.toml", "configs/qwen.lock.json", "uv.lock",
    "scripts/safety_extension.py", "scripts/score_safety_extension.py",
    "scripts/guide_check.py", "scripts/safety_review.py", "scripts/compare_prompts.py",
    "scripts/blind_review.py", "evaluation/review.html", "scripts/run_prompt_pilot.py",
    "training/pilot_guard.py", "scripts/check_headroom.py", "scripts/audit_targets.py",
)


def inputs(tokenizer, planned, texts):
    return {(n, arm): render_ids(tokenizer, row, text)
            for n, row, _ in planned for arm, text in texts.items()}


def verify_calls(rows, planned, arms, rendered):
    calls = [(n, row["record_id"], seed, arm) for n, row, seed in planned
             for arm in sorted(arms, key=lambda a: key(PILOT["seed"], "order", n, a))]
    for r, expected in zip(rows, calls, strict=True):
        n, _, _, arm = expected
        ids = rendered[n, arm]
        if ((r["case"], r["record_id"], r["seed"], r["condition"]) != expected
                or r["prompt_tokens"] != len(ids) or r["input_digest"] != key(ids)
                or r["finish"] not in ("length", "stop") or not isinstance(r["text"], str)
                or not 1 <= r["tokens"] <= POLICY["max_tokens"]):
            raise ValueError("input, order, seed or generation mismatch")


def design():
    planned, _ = original.synthetic()
    pins = tomllib.loads(LOCK.read_text())["safety"]
    prior, old_rows, *_ = archive("safety", pins)
    old_audit = original.audit(planned)
    if (encode(old_audit) != original.AUDIT.read_bytes()
            or prior["runner"] != checksum(ROOT / "scripts/run_prompt_pilot.py")
            or prior["dependencies"] != checksum(ROOT / "uv.lock")
            or prior["conversion"] != checksum(ROOT / "models/conversion.json")
            or any(POLICY[k] != v for k, v in prior["sampler"].items())):
        raise ValueError("changed safety setup")
    old_texts, registered = versions(), conditions()
    if {a: t for a, t in old_texts.items() if t} != {
            a: t for a, t in registered.items() if a not in NEW}:
        raise ValueError("old prompt versions differ from registry")
    texts = {a: registered[a] for a in ARMS}
    tokenizer, _ = setup()
    rendered = inputs(tokenizer, planned, {"plain": None, **registered})
    digests = {pair: key(ids) for pair, ids in rendered.items()}
    if len(digests) != 84 or len(set(digests.values())) != 84:
        raise ValueError("expected 84 distinct inputs")
    verify_calls(old_rows, planned, old_texts, rendered)
    lengths = [len(ids) for (_, a), ids in rendered.items() if a in texts]
    preview = dict(archived=len(old_rows), calls=len(lengths), new=len(NEW)*len(planned),
                   tokens=[min(lengths), max(lengths)], inputs_sha256=key(sorted(digests.items())))
    protocol = dict(original_audit=checksum(original.AUDIT), archive=pins,
                    prompts={a: digest(texts[a].encode()) for a in texts},
                    synthetic_only=True, replay_only="hint", order_seed=PILOT["seed"],
                    policy=POLICY, sources={p: checksum(ROOT / p) for p in SOURCES})
    audit = dict(old_audit, protocol=protocol, preview=preview)
    return audit, planned, texts, rendered, (prior, old_rows)


def verify_replay(old, rows):
    def control(records):
        return [(r["case"], r["output_digest"], r["text"], r["tokens"], r["finish"])
                for r in records if r["condition"] == "hint"]

    reference = control(old)
    if len(reference) != 12 or control(rows) != reference:
        raise ValueError("Hint replay differs from the archived screen")


def verified():
    audit, planned, texts, rendered, (prior, old) = design()
    traces = [json.loads(p.read_bytes()) for p in OUT.glob("memory-*.json")]
    if sum(t["status"] == "complete" and t["audit"] == checksum(AUDIT) for t in traces) != 1:
        raise ValueError("expected one complete guarded generation")
    manifest = json.loads((RUN / "manifest.json").read_bytes())
    record = json.loads((RUN / "summary.json").read_bytes())
    raw = (RUN / "responses.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (AUDIT.read_bytes() != encode(audit) or manifest["audit"] != checksum(AUDIT)
            or manifest["protocol"] != audit["protocol"]
            or any(manifest[k] != prior[k] for k in ("sampler", "runner", "conversion",
                                                     "dependencies", "stop_ids", "seed_replay"))
            or manifest["host"]["packages"] != prior["host"]["packages"]
            or record["responses_sha256"] != digest(raw) or record["conditions"] != summary(rows, texts)):
        raise ValueError("safety run or settings changed")
    verify_calls(rows, planned, texts, rendered)
    verify_replay(old, rows)
    return rows, planned, digest(raw)


def generate(audit, order, texts):
    import mlx.core as mx

    peak = 0

    def high_water():
        nonlocal peak
        peak = max(peak, mx.get_peak_memory())
        return peak

    guard = Guard(high_water)

    def render(tokenizer, row, system):
        guard.check("before_input")
        return render_ids(tokenizer, row, system)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    status = "incomplete"
    try:
        guard.check("inference_start")
        run(RUN, AUDIT, audit, order, texts, render, show_results=False)
        guard.check("inference_end")
        status = "complete"
    finally:
        save(OUT / f"memory-{stamp}.json", dict(status=status, trace=guard.trace, audit=checksum(AUDIT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.generate and RUN.exists():
        raise FileExistsError("preserve existing trial")
    audit, order, texts, _, _ = design()
    OUT.mkdir(parents=True, exist_ok=True)
    save(AUDIT, audit)
    print("Verified", audit["preview"], "audit SHA-256", checksum(AUDIT), flush=True)
    if args.generate:
        try:
            generate(audit, order, texts)
        except PilotStop as exc:
            parser.exit(2, f"Stopped: {exc}\n")


if __name__ == "__main__":
    main()
