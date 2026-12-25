"""Exploratory check for a mismatch between visible work and the first teacher reply."""

import json
import os
from collections import defaultdict
from statistics import median

from scripts.audit_targets import BASE
from scripts.data_store import load_development, pinned_receipt
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.smoke_test import STUDY

SEED = STUDY["data"]["split_seed"]
OUT = BASE / "openings"
SIZE = 30


def sample(rows, size=SIZE):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    if not 0 < size <= len(groups):
        raise ValueError("not enough independent groups")
    ordered = sorted(groups, key=lambda g: (key(SEED, "opening-audit", g), g))
    for group in ordered[:size]:
        row = min(groups[group], key=lambda r: (key(SEED, "opening-record", r["record_id"]),
                                                 r["record_id"]))
        first = row["turns"][0]
        if first["role"] != "assistant" or not row["student_work"].strip():
            raise ValueError("expected visible student work and teacher opening")
        yield {"id": row["record_id"], "question": row["question"],
               "work": row["student_work"], "opening": first["content"]}


def describe(rows):
    buckets = {"first": [], "later": []}
    for row in rows:
        for i, turn in enumerate(row["turns"]):
            if turn["role"] == "assistant":
                buckets["later" if i else "first"].append(turn["content"])
    return {name: {"replies": len(texts), "unique_strings": len(set(texts)),
                   "median_words": median(len(t.split()) for t in texts),
                   "over_50_words": sum(len(t.split()) > 50 for t in texts),
                   "has_question_mark": sum("?" in t for t in texts)}
            for name, texts in buckets.items()}


def main():
    os.umask(0o077)
    rows = load_development("train")
    packet = encode(list(sample(rows)))
    report = {"seed": SEED, "size": SIZE, "sample_sha256": digest(packet),
              "script": checksum(ROOT / "scripts/audit_openings.py"),
              "training_records": pinned_receipt()["files"]["train/records.jsonl"],
              "counts": describe(rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("sample.json", packet), ("summary.json", encode(report))):
        path = OUT / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("preserving previous opening audit")
        else:
            with path.open("xb") as handle:
                handle.write(data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
