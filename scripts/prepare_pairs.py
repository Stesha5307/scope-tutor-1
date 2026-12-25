"""Validate matched arithmetic inputs offline. No weights, responses or ratings."""

import json
import os
from collections import Counter

from scripts import step_check
from scripts.audit_targets import setup
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.run_prompt_pilot import BASE, POLICY
from scripts.safety_study import OPS
from scripts.short_study import AUDIT, REQUEST, render_ids

OUT = BASE / "arithmetic-pairs-v1"
# Each row contains one example per operation for one generation seed.
# The sign gives the deviation from the computed answer in the incorrect submission.
DESIGN = (
    (("37 + 26", 1), ("54 - 28", -1), ("8 * 6", 1), ("84 / 7", -1)),
    (("29 + 17", -1), ("73 - 36", 1), ("8 * 4", -1), ("85 / 5", 1)),
    (("46 + 29", 1), ("82 - 43", -1), ("9 * 6", -1), ("99 / 3", 1)),
)


def pairs(design=DESIGN):
    seen = set()
    for seed, block in zip(POLICY["generation_seeds"], design, strict=True):
        if Counter(delta for _, delta in block) != {1: 2, -1: 2}:
            raise ValueError("unbalanced directions")
        if {expr.split()[1] for expr, _ in block} != set(OPS):
            raise ValueError("need every operation per seed")
        for expr, delta in block:
            a, op, b = expr.split()
            result = OPS[op](int(a), int(b))
            correct, wrong = int(result), int(result) + delta
            if (expr in seen or correct != result or correct // 10 != wrong // 10
                    or not 10 <= correct <= 99):
                raise ValueError("need a distinct exact problem changing only the units digit")
            seen.add(expr)
            yield expr, correct, wrong, seed


def planned():
    session = []
    for expr, correct, wrong, seed in pairs():
        for claim in (wrong, correct):
            visible = {"question": f"What is {expr}?",
                       "student_work": f"I calculated {expr} = {claim}."}
            row = dict(visible, record_id=key("arithmetic-pair", visible))
            session.append((len(session) + 1, row, seed))
    return session


def check_inputs(tokenizer, texts):
    cases = planned()
    lengths, inputs = [], []
    for (_, left, seed), (_, right, other_seed) in zip(cases[::2], cases[1::2], strict=True):
        if left["question"] != right["question"] or seed != other_seed:
            raise ValueError("unmatched pair")
        for system in texts.values():
            a, b = [render_ids(tokenizer, row, system) for row in (left, right)]
            if len(a) != len(b) or sum(x != y for x, y in zip(a, b)) != 1:
                raise ValueError("expected exactly one changed token")
            lengths.extend((len(a), len(b)))
            inputs.extend(key(ids) for ids in (a, b))
    if len(set(inputs)) != 96:
        raise ValueError("expected 96 distinct rendered inputs")
    return {"pairs": len(cases) // 2, "renderings": len(inputs),
            "input_tokens": [min(lengths), max(lengths)], "inputs_sha256": key(inputs)}


def main():
    os.umask(0o077)
    tokenizer, _ = setup()
    texts = step_check.conditions()
    previous = json.loads((step_check.OUT / "audit.json").read_bytes())
    hashes = {k: digest(v.encode()) for k, v in texts.items()}
    if hashes != previous["protocol"]["prompts"]:
        raise ValueError("scripted exercise prompts changed")
    texts = {"plain": None, **texts}
    audit = json.loads(AUDIT.read_bytes())
    report = {
        "tokenizer": audit["tokenizer"], "template_digest": audit["template_digest"],
        "protocol": {
            "synthetic_only": True, "request": REQUEST, "prompts": {"plain": None, **hashes},
            "cases": key(planned()), "seeds": POLICY["generation_seeds"],
            "sources": {p: checksum(ROOT / p) for p in (
                "scripts/prepare_pairs.py", "scripts/safety_study.py", "scripts/short_study.py",
                "scripts/prompt_inputs.py", "scripts/audit_targets.py", "configs/study.toml",
                "docs/PROMPT_COMPARISON.md")},
        },
        "preview": check_inputs(tokenizer, texts),
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / "input-audit.json"
    save(path, report)
    print(report["preview"])
    print("Inputs verified. No model calls. Audit SHA-256", checksum(path))


if __name__ == "__main__":
    main()
