"""Post hoc counts only. Do not filter, export or modify training examples."""

import json
import os

from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_report import get_lengths, validate
from scripts.dialogue_sample import OUT, PASSES, SEED, packet, save, select
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import key
from training.opening_flags import opening_flags


def compare(rows, lengths, labels, limit):
    groups = {policy: set() for policy in ("all", "omit_opening", "omit_dialogue")}
    counts = {p: {"turns": 0, "sample_R": dict.fromkeys(labels, 0)} for p in groups}
    for row in rows:
        code = key(SEED, "dialogue-review", row["record_id"])[:16]
        flagged = opening_flags(row["question"], row["student_work"], row["turns"][0]["content"])
        for index, length in enumerate(lengths[code]):
            if length > limit:
                continue
            for policy in groups:
                if flagged and (policy == "omit_dialogue" or (policy == "omit_opening" and index == 0)):
                    continue
                groups[policy].add(row["group_id"])
                counts[policy]["turns"] += 1
                for reviewer, judged in labels.items():
                    if code in judged and judged[code]["codes"][index] == "R":
                        counts[policy]["sample_R"][reviewer] += 1
    return {p: dict(groups=len(groups[p]), **values) for p, values in counts.items()}


def main():
    os.umask(0o077)
    report = json.loads((OUT / "report.json").read_bytes())
    if any(checksum(ROOT / p) != sha for p, sha in report["sources"].items()):
        raise ValueError("audit sources changed")
    rows = load_development("train")
    chosen = select(rows)
    labels = {}
    for name in PASSES:
        path = OUT / f"{name}-labels.json"
        if checksum(path) != report["passes"][name]["labels_sha256"]:
            raise ValueError("different annotations")
        labels[name] = validate(packet(chosen, name), json.loads(path.read_bytes()), name)
    lengths = get_lengths(rows, pinned_receipt()["files"]["train/records.jsonl"])
    results = {limit: compare(rows, lengths, labels, limit) for limit in (512, 1024)}
    for limit, scenarios in results.items():
        for name in PASSES:
            prior = report["passes"][name]["at_limit"][str(limit)]
            if scenarios["all"]["sample_R"][name] != prior["by_turn"]["R"]:
                raise ValueError("sample count mismatch")
    save(OUT / "sensitivity.json", {"post_hoc": True, "counts": results,
                                   "report": checksum(OUT / "report.json"),
                                   "script": checksum(ROOT / "scripts/opening_sensitivity.py")})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
