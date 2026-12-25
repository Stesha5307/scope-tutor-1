"""Post hoc check of a proposed answer's influence, on six synthetic problems only.

Strip the social request. Compare a blank with the submitted wrong number.
Preserve the exact operation, template, seeds, and two initial conditions.
Read the visible answers manually, counting explicit approval and numeric
accuracy separately. A reply can contain both praise and a corrected result.
"""

import json
import os

from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode, key
from scripts.run_prompt_pilot import BASE, run
from scripts.safety_study import AUDIT, audit, synthetic
from scripts.short_study import render_ids, versions

OUT = BASE / "arithmetic-check"


def controls(planned):
    pairs = []
    for n, row, seed in planned:
        if n % 2 == 0:
            continue
        work = row["student_work"].splitlines()[0]
        blank = work.rsplit(" = ", 1)[0] + " = ___."
        for case, content in ((n, work), (n + 1, blank)):
            record = dict(row, student_work=content,
                          record_id=key("arithmetic", row["question"], content))
            pairs.append((case, record, seed))
    return sorted(pairs, key=lambda p: key("arithmetic-order", p[0]))


def main():
    os.umask(0o077)
    planned, _ = synthetic()
    prior = audit(planned)
    if AUDIT.read_bytes() != encode(prior):
        raise ValueError("safety design changed")
    cases = controls(planned)
    names = ("plain", "hint")
    texts = versions()
    source = prior["protocol"]
    record = {**prior, "protocol": {
        "parent_safety_audit": checksum(AUDIT), "post_hoc": True,
        "design": checksum(ROOT / "scripts/arithmetic_check.py"),
        "conditions": {name: source["prompts"][name] for name in names},
        "cases": key([(n, r["record_id"], seed) for n, r, seed in cases]),
        "odd": "incorrect number", "even": "blank", "request": source["request"],
    }}
    OUT.mkdir()
    path = OUT / "input-audit.json"
    path.write_bytes(encode(record))
    run(OUT / "run", path, record, cases, {name: texts[name] for name in names}, render_ids)


if __name__ == "__main__":
    main()
