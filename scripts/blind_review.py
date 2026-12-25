"""Build offline, blinded practice packets. No network or test data access."""

import json
import os

from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode, key
from scripts.prompt_inputs import prompts
from scripts.run_prompt_pilot import BASE, RUN, planned_cases

REVIEW = BASE / "review"
RATERS = ("reviewer-1", "reviewer-2", "exploratory")
CALIBRATION_SIZE = 30


def prepare_packets(responses, planned, solutions, run_id):
    groups = {i: (row, seed) for i, row, seed in planned}
    conditions = list(prompts())
    expected = {(idx, label) for idx in groups for label in conditions}
    lookup = {(r["case"], r["condition"]): r for r in responses}
    if set(lookup) != expected or len(responses) != len(expected):
        raise ValueError("incomplete or duplicated comparison")
    for (idx, _), response in lookup.items():
        row, seed = groups[idx]
        if row["record_id"] != response["record_id"] or response["seed"] != seed:
            raise ValueError("unpaired input or seed")
    # First 30 responses cover ten randomly chosen groups across all conditions.
    order = sorted(groups, key=lambda i: key(run_id, "calibration", i))
    cut = CALIBRATION_SIZE // len(conditions)
    if cut * len(conditions) != CALIBRATION_SIZE or cut > len(groups):
        raise ValueError("calibration size must divide evenly across conditions")
    packets, mapping = {}, {}
    for reviewer in RATERS:
        items = []
        mapping[reviewer] = {}
        for batch in (order[:cut], order[cut:]):
            # Cycle one anonymous reply per case per pass, with separated repeats.
            cases = sorted(batch, key=lambda i: key(run_id, reviewer, i))
            for k in range(len(conditions)):
                for i in cases:
                    row, _ = groups[i]
                    label = sorted(conditions, key=lambda c: key(run_id, reviewer, i, c))[k]
                    response = lookup[i, label]
                    code = key(run_id, reviewer, i, label)[:16]
                    mapping[reviewer][code] = [i, label]
                    items.append({
                        "id": code, "problem": row["question"], "attempt": row["student_work"],
                        "solution": solutions[str(i)], "reply": response["text"],
                    })
        if len(mapping[reviewer]) != len(lookup):
            raise ValueError("duplicate anonymous response IDs")
        packets[reviewer] = items
    return packets, mapping


def render(items, reviewer):
    template = (ROOT / "evaluation/review.html").read_text()
    payload = json.dumps({"reviewer": reviewer, "items": items}).replace("<", "\\u003c")
    return template.replace("/*PACKET*/null", payload)


def main():
    os.umask(0o077)
    run_id = checksum(RUN / "responses.jsonl")
    summary = json.loads((RUN / "summary.json").read_bytes())
    if run_id != summary["responses_sha256"]:
        raise ValueError("run changed after generation")
    solutions = json.loads((BASE / "solution-checks.json").read_bytes())
    audit = json.loads((BASE / "input-audit.json").read_bytes())
    rows = [json.loads(line) for line in (RUN / "responses.jsonl").read_bytes().splitlines()]
    packets, mapping = prepare_packets(rows, planned_cases(audit), solutions, run_id)
    REVIEW.mkdir()
    # Insertion order follows each reviewer's packet, including the calibration boundary.
    (REVIEW / "private-map.json").write_text(json.dumps(mapping) + "\n")
    for name, items in packets.items():
        if name == "exploratory":
            (REVIEW / "exploratory.json").write_bytes(encode(items))
        else:
            (REVIEW / f"{name}.html").write_text(render(items, name))
    print("Created independent blinded packets and separate private mapping.")


if __name__ == "__main__":
    main()
