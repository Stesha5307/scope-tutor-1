"""Summarize two exploratory AI readings of teacher turns, without training."""

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict

from scripts.check_batches import OUT as BATCHES, PRIOR
from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_sample import OUT, PASSES, SEED, packet, save, select
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from training.batches import Turn
from training.opening_flags import opening_flags

CODES = "IRACGO"


def validate(items, report, reviewer):
    if report["reviewer"] != reviewer or report["packet_sha256"] != digest(encode(items)):
        raise ValueError("incorrect reviewer or packet")
    labels = report["labels"]
    if len(labels) != len(items) or set(labels) != {i["id"] for i in items}:
        raise ValueError("incomplete or mismatched annotations")
    for item in items:
        row = labels[item["id"]]
        codes = row["codes"]
        if (not isinstance(codes, str) or len(codes) != len(item["exchanges"])
                or not codes or set(codes) - set(CODES)):
            raise ValueError("expected one valid code per teacher turn")
        if type(row["name"]) is not int or row["name"] not in (0, 1) or not row["note"].strip():
            raise ValueError("missing name judgment or explanation")
    return labels


def get_lengths(chosen, source_sha):
    """Reconstruct both previously verified CPU batch ledgers before joining the sample."""
    prior = json.loads((PRIOR / "summary.json").read_bytes())
    batches = json.loads((BATCHES / "summary.json").read_bytes())
    path = PRIOR / "lengths.jsonl"
    if (sorted(r["limit"] for r in batches["results"]) != [512, 1024]
            or prior["records"] != source_sha or prior["ledger_sha256"] != checksum(path)
            or prior["ledger_sha256"] != batches["source_ledger"]
            or batches["sources"]["prompts/connect.txt"] != checksum(ROOT / "prompts/connect.txt")):
        raise ValueError("training records, prompt or length audit changed")
    with path.open("rb") as f:
        turns = [(r["group"], r["record"], r["depth"], r["length"] + batches["system_delta"],
                  r["teacher"]) for r in map(json.loads, f) if r["prompt"] == "hint"]
    for result in batches["results"]:
        audit = [asdict(Turn(*t, t[3] > result["limit"])) for t in turns]
        if key(audit) != result["ordered_ledger"]:
            raise ValueError("Connect batch audit mismatch")
    lengths = defaultdict(list)
    for group, record, depth, length, _ in turns:
        if depth != 1 + len(lengths[group, record]):
            raise ValueError("unexpected teacher depth")
        lengths[group, record].append(length)
    return {key(SEED, "dialogue-review", r["record_id"])[:16]: lengths[r["group_id"], r["record_id"]]
            for r in chosen}


def stats(labels, lengths, limit=None):
    sequences = []
    for code, row in labels.items():
        text = "".join(c for c, length in zip(row["codes"], lengths[code], strict=True)
                       if limit is None or length <= limit)
        sequences.append(text)
    counts = Counter("".join(sequences))
    return {"turns": sum(counts.values()), "dialogues": sum(bool(s) for s in sequences),
            "by_turn": {k: counts[k] for k in CODES},
            "by_dialogue": {k: sum(k in s for s in sequences) for k in CODES},
            "in_order": sum(bool(re.search("I.*R.*A", s)) for s in sequences)}


def agreement(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("unpaired labels")
    pairs = [(a[code]["codes"], b[code]["codes"]) for code in a]
    return {
        "turn_matches": sum(x == y for l, r in pairs for x, y in zip(l, r, strict=True)),
        "turns": sum(len(l) for l, _ in pairs),
        "dialogues": len(pairs),
        "both_R": sum("R" in l and "R" in r for l, r in pairs),
        "neither_R": sum("R" not in l and "R" not in r for l, r in pairs),
        "general_matches": sum((l[0] == "G") == (r[0] == "G") for l, r in pairs),
        "name_matches": sum(a[c]["name"] == b[c]["name"] for c in a),
    }


def flags(item):
    return opening_flags(item["problem"], item["work"], item["exchanges"][0]["teacher"])


def openings(items, labels):
    marked = {item["id"]: flags(item) for item in items}
    names = {code for code, r in labels.items() if r["name"]}
    general = {code for code, r in labels.items() if r["codes"][0] == "G"}
    result = {"both": len(names & general)}
    for kind, annotated in (("name", names), ("general", general)):
        flagged = {code for code, tags in marked.items() if kind in tags}
        result[kind] = {"annotated": len(annotated), "flagged": len(flagged),
                        "overlap": len(flagged & annotated)}
    return result


def main():
    os.umask(0o077)
    meta = json.loads((OUT / "sample.json").read_bytes())
    source = pinned_receipt()["files"]["train/records.jsonl"]
    if source != meta["training_records"] or any(checksum(ROOT / p) != sha
                                                for p, sha in meta["sources"].items()):
        raise ValueError("training source or packet design changed")
    rows = load_development("train")
    chosen = select(rows)
    lengths = get_lengths(chosen, source)
    passes, results = {}, {}
    for name in PASSES:
        items = packet(chosen, name)
        if (digest(encode(items)) != meta["packets"][name]
                or checksum(OUT / f"{name}.json") != meta["packets"][name]):
            raise ValueError("packet changed")
        path = OUT / f"{name}-labels.json"
        labels = validate(items, json.loads(path.read_bytes()), name)
        passes[name] = labels
        results[name] = {
            "labels_sha256": checksum(path), "openings": openings(items, labels),
            "full": stats(labels, lengths),
            "at_limit": {limit: stats(labels, lengths, limit) for limit in (512, 1024)},
        }
    tagged = [opening_flags(r["question"], r["student_work"], r["turns"][0]["content"])
              for r in rows]
    report = {
        "sample_sha256": checksum(OUT / "sample.json"),
        "sources": {p: checksum(ROOT / p) for p in (
            "scripts/dialogue_report.py", "training/opening_flags.py", "prompts/connect.txt")},
        "batch_check_sha256": checksum(BATCHES / "summary.json"),
        "passes": results, "agreement": agreement(*passes.values()),
        "opening_screen": {"total": len(rows), "either": sum(map(bool, tagged)),
                           "both": sum(len(tags) == 2 for tags in tagged),
                           **Counter(t for tags in tagged for t in tags)},
    }
    save(OUT / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
