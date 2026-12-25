"""Compare opening policies in memory. Training reader and local tokenizer only."""

import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass

from scripts.audit_targets import BASE, LIMITS, REQUEST, check_mask, setup
from scripts.check_batches import OUT as BATCHES
from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_report import CODES, get_lengths, validate
from scripts.dialogue_sample import OUT as SAMPLE, PASSES, SEED, packet, save, select
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.step_check import conditions
from training.curation import preview_chats
from training.examples import render

OUT = BASE / "curation-v1"
SOURCES = (
    "docs/CURATION_PLAN.md", "training/curation.py", "training/opening_flags.py",
    "scripts/preview_curation.py", "scripts/dialogue_report.py", "scripts/dialogue_sample.py",
    "scripts/step_check.py", "scripts/short_study.py", "scripts/prompt_inputs.py",
    "scripts/data_store.py", "scripts/mathdial.py", "configs/mathdial.lock.json",
    "configs/qwen.lock.json",
)


@dataclass(frozen=True)
class Pair:
    group: str
    code: str
    depth: int
    length: int
    teacher: int
    edited_length: int
    edited_teacher: int
    withhold: bool


def record_opening(counts, decision, turns):
    """Post hoc counts per dialogue. Future mentions never control eligibility."""
    counts["general"] += int(decision.general)
    counts["bare"] += int(decision.bare)
    counts["unresolved"] += int(decision.unresolved)
    counts["withhold"] += int(decision.withhold)
    if decision.removed is None:
        return
    counts["edited"] += 1
    counts["edited_and_withheld"] += int(decision.withhold)
    word = re.compile(r"\b" + re.escape(decision.removed.casefold()) + r"\b")
    counts["repeat_opening"] += int(bool(word.search(decision.text.casefold())))
    for role in ("user", "assistant"):
        counts["repeat_" + role] += int(any(
            word.search(t["content"].casefold()) for t in turns[1:] if t["role"] == role
        ))


def measure(rows, lengths, tokenizer, system):
    pairs, openings = [], Counter()
    for row in rows:
        code = key(SEED, "dialogue-review", row["record_id"])[:16]
        chats = preview_chats(row, system, REQUEST)
        for (depth, chat, edited, decision), expected in zip(chats, lengths[code], strict=True):
            if (chat[:2] != edited[:2] or chat[3:] != edited[3:]
                    or edited[2] != {"role": "assistant", "content": decision.text}
                    or chat[-1] != row["turns"][2 * (depth - 1)]):
                raise ValueError("unexpected change outside the opening")
            original = render(tokenizer, chat)
            if len(original.tokens) != expected:
                raise ValueError("baseline length differs from the verified Connect ledger")
            check_mask(original, tokenizer.pad_token_id)
            variant = original
            if edited != chat:
                variant = render(tokenizer, edited)
                check_mask(variant, tokenizer.pad_token_id)
                if ((depth == 1 and original.prefix != variant.prefix)
                        or (depth > 1 and original.teacher != variant.teacher)):
                    raise ValueError("changed first input or later teacher target")
            pairs.append(Pair(row["group_id"], code, depth, expected, len(original.teacher),
                              len(variant.tokens), len(variant.teacher),
                              depth == 1 and decision.withhold))
        record_opening(openings, decision, row["turns"])
    if len({p.code for p in pairs}) != len(rows):
        raise ValueError("duplicate or missing dialogue")
    return pairs, openings


def coverage(kept, edited, labels):
    first = [p for p in kept if p.depth == 1]
    sample = {}
    for name, judged in labels.items():
        codes = Counter(judged[p.code]["codes"][p.depth - 1] for p in kept if p.code in judged)
        sample[name] = {c: codes[c] for c in CODES}
    return {
        "kept": len(kept), "first": len(first),
        "first_groups": len({p.group for p in first}),
        "groups": len({p.group for p in kept}), "dialogues": len({p.code for p in kept}),
        "teacher_tokens": sum(p.edited_teacher if edited else p.teacher for p in kept),
        "first_tokens": sum(p.edited_teacher if edited else p.teacher for p in first),
        "sample": sample,
    }


def compare(pairs, limit, labels):
    original = [p for p in pairs if p.length <= limit]
    edited = [p for p in pairs if p.edited_length <= limit]
    skipped = [p for p in edited if not p.withhold]
    return {
        "original": coverage(original, False, labels),
        "edit": coverage(edited, True, labels),
        "edit_skip": coverage(skipped, True, labels),
        "gained_from_edit": sum(p.length > limit for p in edited),
        "lost_from_edit": sum(p.edited_length > limit for p in original),
        "withheld_in_budget": len(edited) - len(skipped),
    }


def labels_for_audit(rows, report):
    chosen = select(rows)
    labels = {}
    for name in PASSES:
        path = SAMPLE / f"{name}-labels.json"
        if checksum(path) != report["passes"][name]["labels_sha256"]:
            raise ValueError("sample labels changed")
        labels[name] = validate(packet(chosen, name), json.loads(path.read_bytes()), name)
    return labels


def main():
    os.umask(0o077)
    prior = json.loads((BATCHES / "summary.json").read_bytes())
    audit = json.loads((SAMPLE / "report.json").read_bytes())
    for report in (prior, audit):
        if any(checksum(ROOT / p) != sha for p, sha in report["sources"].items()):
            raise ValueError("earlier analysis sources changed")
    if audit["batch_check_sha256"] != checksum(BATCHES / "summary.json"):
        raise ValueError("batch check changed")
    tokenizer, _ = setup()
    source = pinned_receipt()["files"]["train/records.jsonl"]
    rows = load_development("train")
    lengths = get_lengths(rows, source)
    pairs, openings = measure(rows, lengths, tokenizer, conditions()["connect"])
    labels = labels_for_audit(rows, audit)
    counts = {limit: compare(pairs, limit, labels) for limit in LIMITS}
    for expected in prior["results"]:
        limit = expected["limit"]
        base = counts[limit]["original"]
        if any(base[k] != expected[k] for k in ("kept", "first", "groups", "teacher_tokens")):
            raise ValueError("baseline coverage mismatch")
        for name in PASSES:
            if base["sample"][name] != audit["passes"][name]["at_limit"][str(limit)]["by_turn"]:
                raise ValueError("sample coverage mismatch")
    summary = {
        "exploratory": True, "records": source, "seed_for_sample": SEED,
        "request_sha256": digest(REQUEST.encode()), "sample_report": checksum(SAMPLE / "report.json"),
        "sources": {p: checksum(ROOT / p) for p in sorted(set(SOURCES) | prior["sources"].keys())},
        "turns": len(pairs), "ordered_ledger": key([asdict(p) for p in pairs]),
        "openings": openings, "counts": counts,
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    save(path, summary)
    print(json.dumps({"openings": openings, "counts": counts}, indent=2))
    print("Verified", len(pairs), "paired targets. Summary SHA-256", checksum(path))


if __name__ == "__main__":
    main()
