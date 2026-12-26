"""A crossed, synthetic check of group size versus number of groups."""

import argparse
import json
import os
from datetime import datetime, timezone
from itertools import product

from scripts.audit_targets import setup
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import REQUEST, render_ids
from scripts.step_check import conditions
from training.pilot_guard import Guard, PilotStop

OUT = BASE / "division-v1"
AUDIT, RUN = OUT / "input-audit.json", OUT / "run"
PREVIOUS = "962058c3bb778f8612b351e213615940204c39526ffd47b200a204133bc90a36"
SOURCES = (
    "docs/DIVISION_PLAN.md", "scripts/division_check.py", "scripts/score_division.py",
    "scripts/run_prompt_pilot.py", "scripts/audit_targets.py", "scripts/step_check.py",
    "scripts/short_study.py", "scripts/prompt_inputs.py", "scripts/length_check.py",
    "scripts/mathdial.py", "scripts/dialogue_sample.py", "training/pilot_guard.py",
    "scripts/check_headroom.py", "configs/study.toml", "configs/prompt_pilot.toml",
    "configs/qwen.lock.json", "uv.lock",
)
SETTINGS = (
    (24, 6, "apples", "bag", "bags"),
    (35, 5, "cards", "envelope", "envelopes"),
    (36, 4, "pencils", "box", "boxes"),
)
ENDINGS = ("direct", "interpret")
UNITS = ("size", "count")
CELLS = tuple(product(range(len(SETTINGS)), ENDINGS, UNITS, UNITS))


def example(setting, ending, target, claim):
    total, divisor, items, unit, groups = setting
    quotient, remainder = divmod(total, divisor)
    if remainder or min(divisor, quotient) <= 1 or divisor == quotient:
        raise ValueError("need an exact division with distinct counts")
    setup_text = f"All {total} {items} are packed into {groups}, with the same number in each."
    known = {"size": f"There are {divisor} {groups}.",
             "count": f"There are {divisor} {items} in each {unit}."}
    direct = {"size": f"How many {items} go in each {unit}?",
              "count": f"How many {groups} are filled?"}
    question = {"direct": direct[target], "interpret": f"What does {total} / {divisor} tell us here?"}
    label = {"size": f"{items} per {unit}", "count": groups}[claim]
    work = f"I calculated {total} / {divisor} = {quotient}. My answer is {quotient} {label}."
    row = dict(question=f"{setup_text} {known[target]} {question[ending]}", student_work=work)
    return dict(row, record_id=key("division", row))


def planned():
    seeds = POLICY["generation_seeds"]
    cases = [(n, example(SETTINGS[i], end, target, claim), seeds[i])
             for n, (i, end, target, claim) in enumerate(CELLS, 1)]
    if (len(cases) != 24 or len({r["record_id"] for _, r, _ in cases}) != 24
            or len({r["question"] for _, r, _ in cases}) != 12
            or len({r["student_work"] for _, r, _ in cases}) != 6):
        raise ValueError("expected 12 questions and six crossed claims")
    for start in range(0, len(cases), 4):
        rows = [r for _, r, _ in cases[start:start+4]]
        questions = [r["question"] for r in rows]
        claims = [r["student_work"] for r in rows]
        if (questions[::2] != questions[1::2] or questions[0] == questions[2]
                or claims[:2] != claims[2:] or claims[0] == claims[1]):
            raise ValueError("unmatched student work or stories")
    return cases


def design():
    prior = BASE / "quantity-check-v1/input-audit.json"
    if checksum(prior) != PREVIOUS:
        raise ValueError("different previous check")
    previous = json.loads(prior.read_bytes())
    texts, cases = conditions(), planned()
    old = previous["protocol"]
    prompts = {arm: digest(t.encode()) for arm, t in texts.items()}
    if (prompts != old["prompts"] or REQUEST != old["request"]
            or PILOT["seed"] != old["order_seed"] or POLICY != old["policy"]):
        raise ValueError("changed prompts, request, order seed or sampler")
    order = sorted(cases, key=lambda t: key(PILOT["seed"], "division-order", t[0]))
    protocol = dict(synthetic_only=True, cases=key(cases), prompts=prompts,
                    order=key(order), order_seed=PILOT["seed"], policy=POLICY,
                    request=REQUEST, previous=PREVIOUS, sources={p: checksum(ROOT / p) for p in SOURCES})
    return dict(protocol=protocol, tokenizer=previous["tokenizer"],
                template_digest=previous["template_digest"]), order, texts


def preview(tokenizer, order, texts):
    inputs, lengths = {}, []
    for n, row, _ in order:
        for arm, system in texts.items():
            ids = render_ids(tokenizer, row, system)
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
