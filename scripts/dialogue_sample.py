"""Prepare local training-only dialogue packets, with no selection by content."""

import os

from scripts.audit_openings import SEED, SIZE, sample
from scripts.audit_targets import BASE
from scripts.data_store import load_development, pinned_receipt
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key

OUT = BASE / "dialogue-audit"
PASSES = ("alpha", "beta")


def select(rows, size=SIZE):
    if type(size) is not int or size <= 0:
        raise ValueError("positive group count required")
    lookup = {r["record_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate dialogue ID")
    chosen = list(sample(rows, size * 2))[size:]
    return [lookup[item["id"]] for item in chosen]


def packet(chosen, reviewer):
    if reviewer not in PASSES:
        raise ValueError("unknown AI pass")
    items = []
    for row in chosen:
        exchanges = []
        for i, turn in enumerate(row["turns"]):
            if turn["role"] != ("user" if i % 2 else "assistant"):
                raise ValueError("unexpected speaker order")
            if i % 2:
                exchanges[-1]["student"] = turn["content"]
            else:
                exchanges.append({"teacher": turn["content"]})
        if not exchanges:
            raise ValueError("no teacher turns")
        items.append({"id": key(SEED, "dialogue-review", row["record_id"])[:16],
                      "problem": row["question"], "work": row["student_work"],
                      "exchanges": exchanges})
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("non-unique anonymous IDs")
    return sorted(items, key=lambda item: key(SEED, reviewer, item["id"]))


def save(path, value):
    raw = encode(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("preserving previous audit, contents differ")
    else:
        with path.open("xb") as f:
            f.write(raw)


def main():
    os.umask(0o077)
    rows = load_development("train")
    chosen = select(rows)
    previous = BASE / "openings/sample.json"
    if encode(list(sample(rows))) != previous.read_bytes():
        raise ValueError("earlier opening sample changed")
    report = {
        "training_records": pinned_receipt()["files"]["train/records.jsonl"],
        "previous": checksum(previous), "seed": SEED, "groups": len(chosen),
        "sources": {p: checksum(ROOT / p) for p in (
            "scripts/dialogue_sample.py", "scripts/audit_openings.py", "docs/DIALOGUE_AUDIT.md",
            "configs/mathdial.lock.json")},
        "packets": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name in PASSES:
        items = packet(chosen, name)
        save(OUT / f"{name}.json", items)
        report["packets"][name] = digest(encode(items))
    save(OUT / "sample.json", report)
    print(len(chosen), "training dialogues,", sum(len(item["exchanges"]) for item in items),
          "teacher turns,", checksum(OUT / "sample.json"))


if __name__ == "__main__":
    main()
