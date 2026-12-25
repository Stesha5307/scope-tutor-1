"""Audit a proposed Probe-only comparison on CPU. No model updates or generation."""

import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict

from scripts import run_prompt_pilot as previous
from scripts.audit_targets import BASE, REQUEST, check_mask, setup
from scripts.data_store import load_development, pinned_receipt
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import prompt_ids
from scripts.short_study import render_ids, versions
from training.batches import Batch, Turn
from training.examples import render, teacher_chats
from training.qwen_driver import validate_batches

OUT = BASE / "comparison-preview-v1"
SEED = 41
LIMIT = 512
PROBE = "1b6af19238b1bea44214d202506f0981bacab495d3e72c3ebda9191c234a1906"
ORIGINAL = "75510d34d5ef56dd13dafa3e20feeae7656b002ac98e877a30c87334226c2da5"
SOURCES = (
    "scripts/prepare_comparison.py", "docs/EXPLORATORY_COMPARISON.md",
    "configs/study.toml", "configs/mathdial.lock.json", "configs/qwen.lock.json",
    "configs/prompt_pilot.toml", "scripts/audit_targets.py", "scripts/data_store.py",
    "scripts/run_prompt_pilot.py", "scripts/prompt_inputs.py", "scripts/short_study.py",
    "scripts/mathdial.py", "training/batches.py", "training/examples.py",
    "training/targets.py", "training/qwen_driver.py", "prompts/probe.txt", "uv.lock",
)


def select(turns):
    groups = defaultdict(list)
    seen = set()
    for t in turns:
        identity = (t.record_id, t.depth)
        if identity in seen or t.excluded or not 0 < t.teacher_tokens < t.length <= LIMIT:
            raise ValueError("invalid or duplicate eligible turn")
        seen.add(identity)
        groups[t.group_id].append(t)
    if len(groups) < 32:
        raise ValueError("need at least 32 groups")
    order = sorted(groups, key=lambda g: (key(SEED, "comparison-group", g), g))
    chosen = [min(groups[g], key=lambda t: (key(SEED, "comparison-turn", t.record_id, t.depth),
                                           t.record_id, t.depth)) for g in order[:32]]
    return tuple(sorted(chosen, key=lambda t: (t.length, t.record_id, t.depth)))


def training_batches(rows, tokenizer, prompt):
    turns = []
    total = 0
    for row in rows:
        for depth, messages in teacher_chats(row, prompt, REQUEST):
            x = render(tokenizer, messages)
            total += 1
            if len(x.tokens) <= LIMIT:
                turns.append(Turn(row["group_id"], row["record_id"], depth,
                                  len(x.tokens), len(x.teacher), False))
    selected = select(turns)
    if selected != select(reversed(turns)):
        raise ValueError("order-dependent selection")
    lookup = {r["record_id"]: r for r in rows}
    batches = []
    for turn in selected:
        row = lookup[turn.record_id]
        chat = next(c for d, c in teacher_chats(row, prompt, REQUEST) if d == turn.depth)
        x = render(tokenizer, chat)
        check_mask(x, tokenizer.pad_token_id)
        source = row["turns"][2 * (turn.depth - 1)]
        if (turn.group_id != row["group_id"] or source["role"] != "assistant"
                or tokenizer.decode(list(x.teacher), clean_up_tokenization_spaces=False)
                != source["content"]):
            raise ValueError("teacher target mismatch")
        batches.append(Batch((turn,), (x,), tokenizer.pad_token_id, LIMIT))
    if validate_batches(batches, 151936) != selected:
        raise ValueError("training order changed")
    stats = {
        "total": total, "eligible": len(turns), "eligible_groups": len({t.group_id for t in turns}),
        "selected_groups": len(selected), "min_tokens": selected[0].length,
        "max_tokens": selected[-1].length, "teacher_tokens": sum(t.teacher_tokens for t in selected),
        "input_and_target_tokens": sum(t.length for t in selected),
        "depths": dict(Counter(t.depth for t in selected)),
        "ordered_digest": key([(asdict(t), batch.collate()) for t, batch in zip(selected, batches)]),
    }
    return tuple(batches), stats


def verify_practice(plan, archived, training, tokenizer, prompt):
    controls = {r["case"]: r for r in archived if r["condition"] == "plain"}
    if (len(controls) != len(plan) or len(plan) != 24
            or len({row["group_id"] for _, row, _ in plan}) != 24
            or len({n for n, _, _ in plan}) != 24):
        raise ValueError("expected the original 24 distinct problems")
    train_groups = {r["group_id"] for r in training}
    train_ids = {r["record_id"] for r in training}
    inputs = []
    for n, row, seed in plan:
        if (set(row) != {"group_id", "record_id", "question", "student_work"}
                or row["group_id"] in train_groups or row["record_id"] in train_ids):
            raise ValueError("training overlap or extra grading fields")
        old = controls[n]
        if (old["record_id"] != row["record_id"] or seed != old["seed"]
                or key(prompt_ids(tokenizer, row, None)) != old["input_digest"]):
            raise ValueError("changed original practice case")
        # There is only one token sequence per case. Both conditions must reuse it.
        ids = render_ids(tokenizer, row, prompt)
        inputs.append((n, seed, tuple(ids)))
    if len({token_ids for _, _, token_ids in inputs}) != len(inputs):
        raise ValueError("repeated comparison input")
    return tuple(inputs)


def prepare():
    receipt = pinned_receipt()["files"]
    tokenizer, _ = setup()
    prompt = versions()["probe"]
    if digest(prompt.encode()) != PROBE:
        raise ValueError("different provisional prompt")
    pilot = previous.BASE / "input-audit.json"
    archive = previous.RUN / "responses.jsonl"
    if (checksum(pilot) != "286bfe75e72bec7d611d689368289ff63de07911fa2d4504a9e4cf1e9192b46d"
            or checksum(archive) != ORIGINAL):
        raise ValueError("different practice archive")
    rows = load_development("train")
    plan = previous.planned_cases(json.loads(pilot.read_bytes()))
    archived = [json.loads(line) for line in archive.read_bytes().splitlines()]
    shared = verify_practice(plan, archived, rows, tokenizer, prompt)
    batches, stats = training_batches(rows, tokenizer, prompt)
    sizes = [len(ids) for _, _, ids in shared]
    report = {
        "preview_only": True, "training_seed": SEED, "max_length": LIMIT,
        "training": stats, "prompt_sha256": PROBE, "common_request_sha256": digest(REQUEST.encode()),
        "train_records": receipt["train/records.jsonl"], "practice_records": receipt["prompt/records.jsonl"],
        "practice_archive": ORIGINAL, "practice_groups": len(shared), "training_overlap": 0,
        "practice_input_tokens": [min(sizes), max(sizes)], "paired_inputs": key(shared),
        "seeds": dict(Counter(seed for _, seed, _ in shared)),
        "sources": {p: checksum(ROOT / p) for p in SOURCES},
    }
    return batches, shared, report


def main():
    os.umask(0o077)
    _, _, report = prepare()
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    save(path, report)
    print("Input preview only. No optimization or inference.", checksum(path))
    print(json.dumps({k: report[k] for k in ("training", "practice_groups", "practice_input_tokens",
                                              "training_overlap", "seeds")}))


if __name__ == "__main__":
    main()
