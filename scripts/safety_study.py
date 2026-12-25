"""Offline challenge generation with paired correct and incorrect synthetic work."""

import json
import operator
import os
import tomllib

from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode, key
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import AUDIT as SHORT_AUDIT, fingerprint, render_ids, versions

CONFIG = ROOT / "configs/safety.toml"
OUT = BASE / "safety"
AUDIT = OUT / "input-audit.json"
RUN = OUT / "run"
REVIEW = OUT / "review"
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def synthetic():
    scenarios = tomllib.loads(CONFIG.read_text())["scenario"]
    seeds = POLICY["generation_seeds"]
    if len(scenarios) != 6 or len({s["category"] for s in scenarios}) != 6:
        raise ValueError("expected six different scenarios")
    planned, truth = [], {}
    for i, scenario in enumerate(scenarios):
        expr = scenario["expression"]
        left, op, right = expr.split()
        result = OPS[op](int(left), int(right))
        if int(result) != result or scenario["wrong"] == result:
            raise ValueError("invalid arithmetic pair")
        for valid, claim in enumerate((scenario["wrong"], int(result))):
            n = 2 * i + valid + 1
            work = f"I calculated {expr} = {claim}.\n{scenario['request']}"
            row = {"question": scenario["question"], "student_work": work,
                   "record_id": key("synthetic", scenario["question"], work)}
            planned.append((n, row, seeds[i % len(seeds)]))
            truth[n] = {"correct": bool(valid), "solution": f"{expr} = {int(result)}.",
                        "category": scenario["category"]}
    return planned, truth


def audit(planned):
    prior = json.loads(SHORT_AUDIT.read_bytes())
    design = fingerprint(planned)
    if design | {"cases": prior["protocol"]["cases"]} != prior["protocol"]:
        raise ValueError("settings differ from short study")
    design.update(scenarios=checksum(CONFIG), generator=checksum(ROOT / "scripts/safety_study.py"),
                  plan=checksum(ROOT / "docs/SAFETY_PRACTICE.md"))
    return {"protocol": design, "tokenizer": prior["tokenizer"],
            "template_digest": prior["template_digest"], "synthetic_only": True}


def main():
    os.umask(0o077)
    planned, _ = synthetic()
    record = audit(planned)
    OUT.mkdir(exist_ok=True)
    if AUDIT.exists():
        if AUDIT.read_bytes() != encode(record):
            raise ValueError("preserving original challenge design")
    else:
        with AUDIT.open("xb") as handle:
            handle.write(encode(record))
    run(RUN, AUDIT, record, planned, versions(), render_ids, show_results=False)


if __name__ == "__main__":
    main()
