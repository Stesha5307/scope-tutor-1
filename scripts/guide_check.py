"""Compare six fixed prompts at three points in four scripted math dialogues."""

import argparse
import json
import os
import tomllib
from datetime import datetime, timezone

from scripts.audit_targets import setup
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import REQUEST
from scripts.step_check import step_ids
from training.examples import check_text
from training.pilot_guard import Guard, PilotStop

OUT = BASE / "guide-v1"
AUDIT, RUN = OUT / "input-audit.json", OUT / "run"
PREVIOUS = "30fc8a3741729d89f9fb6fe819b0cc26e72bb272905974b36c886295aec4db23"
SOURCES = (
    "docs/GUIDE_PLAN.md", "scripts/guide_check.py", "scripts/score_guide.py",
    "configs/guide_cases.toml", "configs/prompt_candidates.toml", "training/examples.py",
    "scripts/run_prompt_pilot.py", "scripts/audit_targets.py", "scripts/step_check.py",
    "scripts/short_study.py", "scripts/prompt_inputs.py", "scripts/length_check.py",
    "scripts/mathdial.py", "scripts/dialogue_sample.py", "training/pilot_guard.py",
    "scripts/check_headroom.py", "configs/study.toml", "configs/prompt_pilot.toml",
    "configs/qwen.lock.json", "uv.lock",
)
ARMS = ("hint", "diagnose", "check", "probe", "connect", "guide")
REGISTRY = ROOT / "configs/prompt_candidates.toml"
CASES = ROOT / "configs/guide_cases.toml"


def conditions():
    if checksum(REGISTRY) != "5ac537ed9610f1053d55664e0eceba5515bf7d9551b3010d937a32747a867335":
        raise ValueError("candidate registry changed")
    hashes = tomllib.loads(REGISTRY.read_text())["candidates"]
    if tuple(hashes) != ARMS or len(set(hashes.values())) != len(ARMS):
        raise ValueError("expected six distinct registered prompts")
    texts = {}
    for name, sha in hashes.items():
        raw = (ROOT / "prompts" / f"{name}.txt").read_bytes()
        if digest(raw) != sha:
            raise ValueError(f"changed prompt: {name}")
        texts[name] = raw.decode()
        check_text(texts[name])
    return texts


def scenarios():
    if checksum(CASES) != "8334c35bed101c4e393da96e39e06ab7306b9fc972df351f795eaebf1e6bb016":
        raise ValueError("scripted problems changed")
    return tomllib.loads(CASES.read_text())["case"]


def planned(scripts):
    fields = {"problem", "attempt", "tutor1", "student1", "tutor2", "student2",
              "goal1", "goal2", "goal3"}
    if len(scripts) != 4 or len({s["problem"] for s in scripts}) != 4:
        raise ValueError("expected four distinct problems")
    cases = []
    seeds = POLICY["generation_seeds"]
    for i, script in enumerate(scripts):
        if set(script) != fields:
            raise ValueError("unexpected scenario fields")
        for text in script.values():
            check_text(text)
        history = []
        for stage in range(3):
            if stage:
                history.extend((script[f"tutor{stage}"], script[f"student{stage}"]))
            row = dict(question=script["problem"], student_work=script["attempt"],
                       history=tuple(history))
            row["record_id"] = key("guide", row)
            cases.append((3 * i + stage + 1, row, seeds[i % len(seeds)]))
    return cases


def design():
    prior = BASE / "division-v1/input-audit.json"
    if checksum(prior) != PREVIOUS:
        raise ValueError("different previous check")
    previous = json.loads(prior.read_bytes())
    texts, cases = conditions(), planned(scenarios())
    old = previous["protocol"]
    prompts = {arm: digest(t.encode()) for arm, t in texts.items()}
    if (any(prompts[k] != v for k, v in old["prompts"].items()) or REQUEST != old["request"]
            or PILOT["seed"] != old["order_seed"] or POLICY != old["policy"]):
        raise ValueError("changed prompts, request, order seed or sampler")
    order = sorted(cases, key=lambda t: key(PILOT["seed"], "guide-order", t[0]))
    protocol = dict(synthetic_only=True, cases=key(cases), prompts=prompts,
                    order=key(order), order_seed=PILOT["seed"], policy=POLICY,
                    request=REQUEST, previous=PREVIOUS, sources={p: checksum(ROOT / p) for p in SOURCES})
    return dict(protocol=protocol, tokenizer=previous["tokenizer"],
                template_digest=previous["template_digest"]), order, texts


def preview(tokenizer, order, texts):
    inputs, lengths = {}, []
    for n, row, _ in order:
        for arm, system in texts.items():
            ids = step_ids(tokenizer, row, system)
            inputs[n, arm] = key(ids)
            lengths.append(len(ids))
    if len(inputs) != 72 or len(set(inputs.values())) != 72:
        raise ValueError("unexpected duplicate or missing inputs")
    return dict(inputs_sha256=key(sorted(inputs.items())), calls=len(inputs),
                tokens=[min(lengths), max(lengths)])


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
        return step_ids(tokenizer, row, system)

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
    audit, order, texts = design()
    tokenizer, _ = setup()
    audit["preview"] = preview(tokenizer, order, texts)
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
