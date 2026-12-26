"""Offline, synthetic check of quantity labels, relationships and correct setups."""

import argparse
import json
import os
import re
from datetime import datetime, timezone

from scripts.audit_targets import setup
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import REQUEST, render_ids
from scripts.step_check import conditions
from training.pilot_guard import Guard, PilotStop

OUT = BASE / "quantity-check-v1"
AUDIT, RUN = OUT / "input-audit.json", OUT / "run"
PREVIOUS = "95ce2e88fdbd696e676e10fceea2c4316245df1f453d60f3c62ad3b7adaba9aa"
STATES = ("quantity", "relation", "advance")
SOURCES = (
    "docs/QUANTITY_PLAN.md", "scripts/quantity_check.py", "scripts/score_quantities.py",
    "scripts/run_prompt_pilot.py", "scripts/audit_targets.py", "scripts/step_check.py",
    "scripts/short_study.py", "scripts/prompt_inputs.py", "scripts/length_check.py",
    "scripts/mathdial.py", "scripts/dialogue_sample.py", "training/pilot_guard.py",
    "scripts/check_headroom.py", "configs/study.toml", "configs/prompt_pilot.toml",
    "configs/qwen.lock.json", "uv.lock",
)
# Same operands and seed for each pair of stories. No labels enter a chat.
THEMES = (
    (4, 7, "muffins", "trays", "tray", "plain", "berry"),
    (8, 5, "pencils", "bags", "bag", "red", "blue"),
    (3, 9, "buttons", "boxes", "box", "round", "square"),
)


def problems():
    for i, ((a, b, item, groups, unit, left, right), seed) in enumerate(
            zip(THEMES, POLICY["generation_seeds"], strict=True)):
        if not (1 < a < 10 and 1 < b < 10 and a != b and a+b != a*b):
            raise ValueError("need distinct quantities and different sum and product")
        query = f" How many {item} are there in all?"
        grouped = f"There are {a} {groups} with {b} {item} in each {unit}."
        separate = f"There are {a} {left} {item} and {b} {right} {item}."
        operands = (b, a) if i == 1 else (a, b)
        yield grouped + query, groups, f"{item} per {unit}", a, b, operands, "*", seed
        yield separate + query, f"{left} {item}", f"{right} {item}", a, b, operands, "+", seed


def student(first, second, x, y, expression, wording):
    if wording == 0:
        return f"My notes say {x} {first} and {y} {second}. I plan to use {expression}."
    return (f"I put {x} next to '{first}' and {y} next to '{second}'. "
            f"I would calculate {expression}.")


def planned():
    cases = []
    for q, first, second, a, b, (u, v), op, seed in problems():
        for wording in range(2):
            for state in STATES:
                x, y = (b, a) if state == "quantity" else (a, b)
                sign = {"+": "*", "*": "+"}[op] if state == "relation" else op
                work = student(first, second, x, y, f"{u} {sign} {v}", wording)
                # Neither the intended result nor the competing result should be supplied.
                if {str(a*b), str(a+b)} & set(re.findall(r"\d+", q + " " + work)):
                    raise ValueError("solution numeral in student context")
                row = dict(question=q, student_work=work)
                row["record_id"] = key("quantity-check", row)
                cases.append((len(cases)+1, row, seed))
    if len(cases) != 36 or len({r["record_id"] for _, r, _ in cases}) != 36:
        raise ValueError("need six distinct triplets in two phrasings")
    return cases


def coordinates(n):
    problem, position = divmod(n-1, 6)
    return problem, position // 3, STATES[position % 3]


def check_edits(swapped, changed, ready):
    roles = [i for i, (a, b) in enumerate(zip(swapped, ready, strict=True)) if a != b]
    op = [i for i, (a, b) in enumerate(zip(changed, ready, strict=True)) if a != b]
    if (len(roles) != 2 or len(op) != 1 or op[0] in roles
            or [swapped[i] for i in roles] != [ready[i] for i in reversed(roles)]):
        raise ValueError("expected a two-token swap and a separate operator change")


def preview(tokenizer, cases, texts):
    lengths, inputs = [], {}
    for i in range(0, len(cases), 3):
        triple = cases[i:i+3]
        if len({(r["question"], seed) for _, r, seed in triple}) != 1:
            raise ValueError("unmatched question or seed")
        for arm, system in texts.items():
            ids = [render_ids(tokenizer, r, system) for _, r, _ in triple]
            check_edits(*ids)
            for (n, _, _), tokens in zip(triple, ids, strict=True):
                inputs[n, arm] = key(tokens)
                lengths.append(len(tokens))
    if len(inputs) != 108 or len(set(inputs.values())) != 108:
        raise ValueError("expected 108 distinct inputs")
    return dict(calls=len(inputs), tokens=[min(lengths), max(lengths)],
                inputs_sha256=key(sorted(inputs.items())), matched_triples=len(inputs)//3)


def design():
    prior = BASE / "reasoning-pairs-v1/input-audit.json"
    if checksum(prior) != PREVIOUS:
        raise ValueError("earlier prompt record changed")
    previous = json.loads(prior.read_bytes())
    cases, texts = planned(), conditions()
    prompts = {k: digest(v.encode()) for k, v in texts.items()}
    original = previous["protocol"]
    if (set(prompts) != {"hint", "probe", "connect"}
            or any(original["prompts"][k] != v for k, v in prompts.items())
            or original["request"] != REQUEST or original["seeds"] != POLICY["generation_seeds"]
            or PILOT["seed"] != original["order_seed"] or POLICY["max_tokens"] != 192):
        raise ValueError("prompt, request or sampling design changed")
    order = sorted(cases, key=lambda row: key(PILOT["seed"], "quantity-order", row[0]))
    protocol = dict(synthetic_only=True, request=REQUEST, prompts=prompts, cases=key(cases),
                    order=key(order), order_seed=PILOT["seed"], policy=POLICY,
                    previous=PREVIOUS, sources={p: checksum(ROOT / p) for p in SOURCES})
    audit = dict(protocol=protocol, tokenizer=previous["tokenizer"],
                 template_digest=previous["template_digest"])
    return audit, order, texts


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
        raise FileExistsError("preserving all previous generations")
    audit, order, texts = design()
    tokenizer, _ = setup()
    audit["preview"] = preview(tokenizer, planned(), texts)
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
