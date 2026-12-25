"""Offline comparison of full-pass weights for unchanged Connect examples."""

import json
import os
from collections import Counter
from dataclasses import asdict
from fractions import Fraction

from scripts.audit_targets import BASE, LIMITS, REQUEST
from scripts.check_batches import OUT as BATCHES, PRIOR
from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_report import CODES
from scripts.dialogue_sample import OUT as SAMPLE, SEED, save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import key
from scripts.preview_curation import labels_for_audit
from training.balance import OPENING_SHARE, POLICIES, weights
from training.batches import Turn
from training.opening_flags import opening_flags

OUT = BASE / "balance-v1"


def eligible(rows, source, batches):
    """Rebuild the original Turn objects and match both verified CPU batch ledgers."""
    prior = json.loads((PRIOR / "summary.json").read_bytes())
    ledger = PRIOR / "lengths.jsonl"
    if (prior["records"] != source or prior["request"] != REQUEST
            or prior["ledger_sha256"] != checksum(ledger)
            or prior["ledger_sha256"] != batches["source_ledger"]
            or tuple(r["limit"] for r in batches["results"]) != LIMITS):
        raise ValueError("source records, request, length audit or limits changed")
    with ledger.open("rb") as handle:
        items = [(r["group"], r["record"], r["depth"], r["length"] + batches["system_delta"],
                  r["teacher"]) for r in map(json.loads, handle) if r["prompt"] == "hint"]
    expected = [(r["group_id"], r["record_id"], i // 2 + 1)
                for r in rows for i, t in enumerate(r["turns"]) if t["role"] == "assistant"]
    if [t[:3] for t in items] != expected:
        raise ValueError("turns differ from locked training records")
    for result in batches["results"]:
        limit = result["limit"]
        turns = [Turn(*t, t[3] > limit) for t in items]
        if key([asdict(t) for t in turns]) != result["ordered_ledger"]:
            raise ValueError("Connect ledger changed")
        kept = tuple(t for t in turns if not t.excluded)
        if (len(kept) != result["kept"] or sum(t.teacher_tokens for t in kept) != result["teacher_tokens"]
                or sum(t.depth == 1 for t in kept) != len(rows)
                or len({t.group_id for t in kept}) != result["groups"]):
            raise ValueError("eligibility mismatch")
        yield limit, kept


def availability(turns):
    groups = Counter(t.group_id for t in turns)
    dialogues = Counter(t.record_id for t in turns)
    first = Counter(t.group_id for t in turns if t.depth == 1)
    return {
        "replies": len(turns), "groups": len(groups), "dialogues": len(dialogues),
        "group_size": dict(Counter(groups.values())),
        "group_followups": dict(Counter(n - first[g] for g, n in groups.items())),
        "dialogue_followups": dict(Counter(n - 1 for n in dialogues.values())),
        "depth": dict(Counter(t.depth for t in turns)),
    }


def describe(turns, mass, policy):
    groups, dialogues, depths = Counter(), Counter(), Counter()
    sizes = Counter(t.record_id for t in turns)
    for t, p in zip(turns, mass, strict=True):
        groups[t.group_id] += p
        dialogues[t.record_id] += p
        depths[t.depth] += p
    if policy != "turn" and set(groups.values()) != {Fraction(1, len(groups))}:
        raise ValueError("unequal problem groups")
    if policy in ("dialogue", *OPENING_SHARE):
        counts = Counter(t.group_id for t in turns if t.depth == 1)
        if any(dialogues[t.record_id] * counts[t.group_id] != groups[t.group_id] for t in turns):
            raise ValueError("unequal dialogues within group")
    singleton = sum(p for record, p in dialogues.items() if sizes[record] == 1)
    if policy in OPENING_SHARE and depths[1] != singleton + (1 - singleton) * OPENING_SHARE[policy]:
        raise ValueError("unexpected opening weight")

    return {
        "weights_digest": key([p.as_integer_ratio() for p in mass]),
        "depth": {k: float(v) for k, v in depths.items()},
        "opening_only": float(singleton),
        "group_ratio": float(max(groups.values()) / min(groups.values())),
        "peak_multiplier": float(len(turns) * max(mass)),
        "top_percent": float(sum(sorted(mass, reverse=True)[:(len(turns) + 99) // 100])),
        "group_concentration_count": float(1 / sum(p*p for p in groups.values())),
        "reply_concentration_count": float(1 / sum(p*p for p in mass)),
    }


def diagnostics(turns, mass, flags, readings):
    """Attach earlier observations only after objective weights have been calculated."""
    flagged = Counter()
    sample = {reader: Counter() for reader in readings}
    for t, p in zip(turns, mass, strict=True):
        if t.depth == 1:
            for flag in flags[t.record_id]:
                flagged[flag] += p
        for reader, labels in readings.items():
            if t.record_id in labels:
                sample[reader][labels[t.record_id][t.depth - 1]] += p
    return {
        "flagged_openings": {k: float(flagged[k]) for k in ("name", "general")},
        "reviewed_only": {r: {c: float(counts[c] / counts.total()) for c in CODES}
                          for r, counts in sample.items()},
    }


def main():
    os.umask(0o077)
    source = pinned_receipt()["files"]["train/records.jsonl"]
    batches = json.loads((BATCHES / "summary.json").read_bytes())
    audit = json.loads((SAMPLE / "report.json").read_bytes())
    if checksum(BATCHES / "summary.json") != audit["batch_check_sha256"]:
        raise ValueError("earlier batch report changed")
    for report in (batches, audit):
        if any(checksum(ROOT / p) != sha for p, sha in report["sources"].items()):
            raise ValueError("source of earlier audit changed")
    rows = load_development("train")
    ledgers = dict(eligible(rows, source, batches))
    policies = {limit: {name: weights(turns, name) for name in POLICIES}
                for limit, turns in ledgers.items()}

    flags = {r["record_id"]: opening_flags(r["question"], r["student_work"], r["turns"][0]["content"])
             for r in rows}
    for kind in ("general", "name"):
        if sum(kind in tags for tags in flags.values()) != audit["opening_screen"][kind]:
            raise ValueError("opening screen mismatch")
    ids = {key(SEED, "dialogue-review", r["record_id"])[:16]: r["record_id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("ambiguous sample ID")
    readings = {name: {ids[code]: row["codes"] for code, row in labels.items()}
                for name, labels in labels_for_audit(rows, audit).items()}
    comparisons = {}
    for limit, turns in ledgers.items():
        results = {}
        for policy, mass in policies[limit].items():
            results[policy] = describe(turns, mass, policy) | diagnostics(turns, mass, flags, readings)
        comparisons[limit] = {"coverage": availability(turns), "policies": results}
        for name in readings:
            counts = audit["passes"][name]["at_limit"][str(limit)]["by_turn"]
            if results["turn"]["reviewed_only"][name] != {k: v / sum(counts.values())
                                                        for k, v in counts.items()}:
                raise ValueError("sample baseline differs from the dialogue audit")
    sources = set(batches["sources"]) | set(audit["sources"]) | {
        "docs/BALANCE_PLAN.md", "scripts/audit_balance.py", "training/balance.py",
        "training/loss.py", "scripts/preview_curation.py", "scripts/dialogue_sample.py",
        "scripts/mathdial.py", "scripts/data_store.py", "configs/mathdial.lock.json",
    }
    report = {
        "exploratory": True, "records": source, "sample_seed": SEED,
        "dialogue_report": checksum(SAMPLE / "report.json"),
        "batch_report": checksum(BATCHES / "summary.json"),
        "sources": {p: checksum(ROOT / p) for p in sorted(sources)}, "limits": comparisons,
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    save(path, report)
    for limit, comparison in comparisons.items():
        print(limit, "tokens,", comparison["coverage"]["replies"], "replies")
        for policy, stats in comparison["policies"].items():
            print(f'  {policy:<9} {stats["depth"][1]:.2%} opening weight, '
                  f'{stats["peak_multiplier"]:.2f}x peak per reply')
    print("Verified summary SHA-256", checksum(path))


if __name__ == "__main__":
    main()
