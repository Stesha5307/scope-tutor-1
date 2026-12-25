"""Verify CPU batches against the previous length ledger. No model or optimizer."""

import json
import os
from collections import Counter
from dataclasses import asdict

from scripts.audit_targets import BASE, LIMITS, OUT as PRIOR, REQUEST, STUDY, setup
from scripts.data_store import load_development, pinned_receipt
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.step_check import conditions
from training.batches import iter_batches

OUT = BASE / "connect-batches"


def check(rows, tokenizer, system, *, maximum, size, expected):
    originals = {r["record_id"]: r for r in rows}
    ledger = []
    stream = iter_batches(rows, tokenizer, system=system, request=REQUEST,
                          batch_size=size, max_length=maximum, audit=ledger.append)
    seen = []
    batch_sizes = Counter()
    padding = 0
    for batch in stream:
        tokens, masks = batch.collate()
        batch_sizes[len(tokens)] += 1
        for turn, ids, mask in zip(batch.turns, tokens, masks, strict=True):
            selected = [token for token, keep in zip(ids[1:], mask, strict=True) if keep]
            source = originals[turn.record_id]["turns"][2 * (turn.depth - 1)]
            if (turn.excluded or source["role"] != "assistant"
                    or len(selected) != turn.teacher_tokens
                    or tokenizer.decode(selected, clean_up_tokenization_spaces=False)
                    != source["content"]):
                raise ValueError("batch target differs from the original teacher turn")
            if (len(ids) > maximum or turn.length > len(ids)
                    or ids[turn.length:] != [tokenizer.pad_token_id] * (len(ids) - turn.length)):
                raise ValueError("unexpected truncation or padding")
            padding += len(ids) - turn.length
            seen.append(turn)
    actual = [(t.group_id, t.record_id, t.depth, t.length, t.teacher_tokens) for t in ledger]
    if actual != expected or seen != [t for t in ledger if t.length <= maximum]:
        raise ValueError("lost, changed or reordered turns")
    if any(t.excluded != (t.length > maximum) for t in ledger):
        raise ValueError("wrong exclusion")
    return {
        "limit": maximum, "cpu_batch_size": size, "batch_counts_by_size": dict(batch_sizes),
        "padding_tokens": padding, "kept": len(seen), "excluded": len(ledger) - len(seen),
        "teacher_tokens": sum(t.teacher_tokens for t in seen),
        "groups": len({t.group_id for t in seen}), "first": sum(t.depth == 1 for t in seen),
        "ordered_ledger": key([asdict(t) for t in ledger]),
    }


def main():
    os.umask(0o077)
    tok, _ = setup()
    texts = conditions()
    summary = json.loads((PRIOR / "summary.json").read_bytes())
    ledger = PRIOR / "lengths.jsonl"
    if (summary["ledger_sha256"] != checksum(ledger)
            or summary["records"] != pinned_receipt()["files"]["train/records.jsonl"]
            or summary["system_sha256"]["hint"] != digest(texts["hint"].encode())
            or summary["request"] != REQUEST):
        raise ValueError("previous coverage audit differs")
    # The system message is delimited. Its change in length should be the only delta.
    lengths = {name: len(tok.encode(text, add_special_tokens=False)) for name, text in texts.items()}
    delta = lengths["connect"] - lengths["hint"]
    with ledger.open("rb") as f:
        expected = [(v["group"], v["record"], v["depth"], v["length"] + delta, v["teacher"])
                    for v in map(json.loads, f) if v["prompt"] == "hint"]
    rows = load_development("train")
    results = []
    for maximum, size in zip(LIMITS, (STUDY["pilot"]["batch_size"], 3), strict=True):
        result = check(rows, tok, texts["connect"], maximum=maximum, size=size, expected=expected)
        print(json.dumps(result), flush=True)
        results.append(result)
    report = encode({"source_ledger": checksum(ledger), "system_delta": delta,
                     "sources": {p: checksum(ROOT / p) for p in (
                         "scripts/check_batches.py", "training/batches.py", "training/examples.py",
                         "training/targets.py", "scripts/audit_targets.py", "configs/study.toml",
                         "prompts/connect.txt", "uv.lock")}, "results": results})
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    if path.exists():
        if path.read_bytes() != report:
            raise ValueError("preserving previous report")
    else:
        with path.open("xb") as handle:
            handle.write(report)
    print("Checked both lengths", digest(report))


if __name__ == "__main__":
    main()
