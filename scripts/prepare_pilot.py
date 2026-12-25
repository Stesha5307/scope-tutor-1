"""Audit the provisional resource workload on CPU. No model loader or optimizer."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict

from scripts.audit_balance import eligible
from scripts.audit_targets import BASE, REQUEST, check_mask, setup
from scripts.check_batches import OUT as BATCHES
from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.smoke_test import STUDY
from scripts.step_check import conditions
from training.examples import render, teacher_chats
from training.pilot_guard import PEAK_LIMIT, RELOAD_TOLERANCE, TARGET
from training.pilot_workload import choose

OUT = BASE / "resource-preview-v2"
PILOT = STUDY["pilot"]


def verify_targets(rows, selected, tokenizer, system):
    """Verify complete shifted targets and return an ordered digest, without exporting tokens."""
    lookup = {r["record_id"]: r for r in rows}
    fingerprints = []
    for turn in selected:
        row = lookup[turn.record_id]
        if row["group_id"] != turn.group_id:
            raise ValueError("turn group changed")
        chat = next(c for depth, c in teacher_chats(row, system, REQUEST) if depth == turn.depth)
        x = render(tokenizer, chat)
        check_mask(x, tokenizer.pad_token_id)
        original = row["turns"][2 * (turn.depth - 1)]
        if (len(x.tokens) != turn.length or len(x.teacher) != turn.teacher_tokens
                or len(x.tokens) > PILOT["max_seq_length"] or original["role"] != "assistant"
                or tokenizer.decode(list(x.teacher), clean_up_tokenization_spaces=False)
                != original["content"]):
            raise ValueError("rendered training target differs from the audited turn")
        fingerprints.append(key(asdict(turn), x.prefix, x.teacher, x.suffix))
    return key(fingerprints)


def describe(eligible_turns, chosen):
    ranked = sorted(eligible_turns, key=lambda t: (
        t.length, key(PILOT["seed"], "resource-pilot", t.group_id, t.record_id, t.depth)))
    targets = {ranked[j * (len(ranked) - 1) // 31] for j in range(32)}
    if (chosen != choose(reversed(eligible_turns), seed=PILOT["seed"])
            or len(chosen) != 32 or len({t.group_id for t in chosen}) != 32
            or chosen[-1].length != ranked[-1].length):
        raise ValueError("unstable workload or missing coverage")
    windows = []
    for start in range(0, 32, 8):
        block = chosen[start:start + 8]
        windows.append({
            "lengths": [t.length for t in block], "teacher_tokens": [t.teacher_tokens for t in block],
            "depths": [t.depth for t in block], "coefficient": "1/8",
        })
    return {
        "eligible": len(eligible_turns), "replies": len(chosen),
        "groups": len({t.group_id for t in chosen}), "substitutions": len(targets - set(chosen)),
        "depths": dict(Counter(t.depth for t in chosen)),
        "rendered_tokens": sum(t.length for t in chosen),
        "teacher_tokens": sum(t.teacher_tokens for t in chosen), "windows": windows,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.umask(0o077)
    if (PILOT["train"] is not False or STUDY["test_released"] is not False
            or (PILOT["microsteps"], PILOT["grad_accumulation_steps"], PILOT["batch_size"],
                PILOT["max_seq_length"], PILOT["seed"]) != (32, 8, 1, 512, 41)):
        raise ValueError("preview only supports the original disabled pilot")
    path = BATCHES / "summary.json"
    batches = json.loads(path.read_bytes())
    if any(checksum(ROOT / p) != sha for p, sha in batches["sources"].items()):
        raise ValueError("Connect audit sources changed")
    source = pinned_receipt()["files"]["train/records.jsonl"]
    rows = load_development("train")
    turns = dict(eligible(rows, source, batches))[512]
    selected = choose(turns, seed=PILOT["seed"])
    coverage = describe(turns, selected)
    tok, _ = setup()
    system = conditions()["connect"]
    inputs = verify_targets(rows, selected, tok, system)
    sources = set(batches["sources"]) | {
        "configs/mathdial.lock.json", "configs/qwen.lock.json", "docs/RESOURCE_PILOT_PLAN.md",
        "scripts/audit_balance.py", "scripts/prepare_pilot.py", "scripts/check_headroom.py",
        "scripts/data_store.py", "scripts/mathdial.py", "scripts/short_study.py",
        "scripts/step_check.py", "scripts/prompt_inputs.py", "training/pilot_guard.py",
        "training/pilot_workload.py", "training/weighted_loss.py", "training/balance.py",
    }
    report = {
        "preview_only": True, "training_enabled": False, "optimizer_updates": 0,
        "prompt": "connect", "frozen": False, "seed": PILOT["seed"], "stage": "train",
        "training_records": source, "batch_audit": checksum(path),
        "request_digest": digest(REQUEST.encode()), "ordered_examples": inputs,
        "workload": coverage, "entry_bytes": TARGET, "peak_limit_bytes": PEAK_LIMIT,
        "reload_tolerance": RELOAD_TOLERANCE,
        "sources": {p: checksum(ROOT / p) for p in sorted(sources)},
    }
    previous = BASE / "resource-preview-v1" / "summary.json"
    if previous.exists():
        prior = json.loads(previous.read_bytes())
        if any(report[k] != prior[k] for k in report if k != "sources"):
            raise ValueError("pilot preview differs from the original workload")
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "summary.json", report)
    print("Preview only. Connect is provisional. Qwen updates are disabled.")
    print(json.dumps(coverage))
    print("Preview SHA-256", checksum(OUT / "summary.json"))


if __name__ == "__main__":
    main()
