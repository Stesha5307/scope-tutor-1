"""Offline eligibility and mask audit, restricted to training records. No optimizer."""

import json
import os
from collections import Counter

from scripts.data_store import load_development, pinned_receipt
from scripts.fetch_qwen import CONVERTED, ROOT, checksum
from scripts.mathdial import digest, encode
from scripts.short_study import AUDIT, PILOT, POLICY, REQUEST, render_ids, versions
from scripts.smoke_test import STUDY
from training.examples import collate, render, teacher_chats

BASE = ROOT / "results/phase4"
OUT = BASE / "target-audit"
LIMITS = (STUDY["pilot"]["max_seq_length"], 1024)


def setup():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer

    lock = json.loads((ROOT / "configs/qwen.lock.json").read_bytes())
    prior = json.loads(AUDIT.read_bytes())
    for name in ("tokenizer.json", "tokenizer_config.json"):
        sha = lock["phase3_conversion_sha256"][name]
        if checksum(CONVERTED / name) != sha or sha != prior["tokenizer"][name]:
            raise ValueError("tokenizer differs from the local checkpoint and practice run")
    tok = AutoTokenizer.from_pretrained(str(CONVERTED), local_files_only=True,
                                        trust_remote_code=False)
    if (STUDY["model"]["enable_thinking"] or (tok.pad_token_id, tok.eos_token_id) != (151643, 151645)
            or digest(tok.chat_template.encode()) != prior["template_digest"]):
        raise ValueError("unexpected template, thinking or padding")
    prompts = {k: v for k, v in versions().items() if v is not None}
    hashes = {k: digest(v.encode()) for k, v in prompts.items()}
    if (hashes != {k: v for k, v in prior["protocol"]["prompts"].items() if k != "plain"}
            or prior["protocol"]["request"] != REQUEST):
        raise ValueError("short-reply practice changed")
    ordered = sorted(prompts, key=lambda k: (len(tok.encode(prompts[k], add_special_tokens=False)), k))
    return tok, {k: prompts[k] for k in (ordered[0], ordered[-1])}


def check_mask(example, pad_id):
    """Check shifted positions using direct indices independent of the reference mask."""
    rows, masks = collate([example], pad_id=pad_id, max_length=len(example.tokens))
    selected = [i for i, keep in enumerate(masks[0]) if keep]
    start = len(example.prefix) - 1
    if (selected != list(range(start, start + len(example.teacher)))
            or tuple(rows[0][i + 1] for i in selected) != example.teacher):
        raise ValueError("teacher supervision misaligned")


def measure(tokenizer, rows, prompts):
    ledger = []
    for j, row in enumerate(rows, 1):
        for name, text in prompts.items():
            for depth, chat in teacher_chats(row, text, REQUEST):
                example = render(tokenizer, chat)
                check_mask(example, tokenizer.pad_token_id)
                if any(row[field] in m["content"] for field in ("record_id", "group_id")
                       for m in chat):
                    raise ValueError("identifier in chat")
                first = depth == 1
                fits = len(example.prefix) + POLICY["max_tokens"] <= PILOT["context_limit"]
                if first and fits and tuple(render_ids(tokenizer, row, text)) != example.prefix:
                    raise ValueError("first reply has different context from practice")
                ledger.append({
                    "group": row["group_id"], "record": row["record_id"], "prompt": name,
                    "depth": depth, "length": len(example.tokens), "teacher": len(example.teacher),
                    "non_ascii_teacher": not chat[-1]["content"].isascii(),
                    "first_over_inference_budget": first and not fits,
                    "excluded_over": [limit for limit in LIMITS if len(example.tokens) > limit],
                })
        if j % 500 == 0:
            print(f"Checked {j} dialogues", flush=True)
    return ledger


def counts(entries):
    return {
        "replies": len(entries), "teacher_tokens": sum(r["teacher"] for r in entries),
        "groups": len({r["group"] for r in entries}), "dialogues": len({r["record"] for r in entries}),
        "first": sum(r["depth"] == 1 for r in entries),
        "by_depth": dict(Counter(r["depth"] for r in entries)),
    }


def summary(ledger, prompts):
    report = {}
    for name in prompts:
        rows = [r for r in ledger if r["prompt"] == name]
        keys = {(r["group"], r["record"], r["depth"]) for r in rows}
        if not rows or len(keys) != len(rows):
            raise ValueError("empty or duplicate teacher examples")
        report[name] = {
            "all": counts(rows), "non_ascii_teacher": sum(r["non_ascii_teacher"] for r in rows),
            "first_over_inference_budget": sum(r["first_over_inference_budget"] for r in rows),
            "kept": {limit: counts([r for r in rows if limit not in r["excluded_over"]])
                     for limit in LIMITS},
        }
    return report


def save(directory, ledger, report):
    data = b"".join(encode(row) for row in ledger)
    report = dict(report, ledger_sha256=digest(data))
    files = {"lengths.jsonl": data, "summary.json": encode(report)}
    if directory.exists():
        if any((directory / name).read_bytes() != body for name, body in files.items()):
            raise ValueError("different audit, preserving existing results")
        print("Matched previous audit byte for byte.")
        return
    directory.mkdir(parents=True)
    for name, contents in files.items():
        with (directory / name).open("xb") as out:
            out.write(contents)


def main():
    os.umask(0o077)
    tok, prompts = setup()
    rows = load_development("train")
    ledger = measure(tok, rows, prompts)
    results = summary(ledger, prompts)
    expected = sum(t["role"] == "assistant" for r in rows for t in r["turns"])
    for report in results.values():
        if report["all"]["replies"] != expected or report["all"]["first"] != len(rows):
            raise ValueError("unaccounted teacher replies")
    sources = ["scripts/audit_targets.py", "training/examples.py", "training/targets.py",
               "configs/study.toml", "configs/mathdial.lock.json", "configs/qwen.lock.json",
               "scripts/short_study.py", "scripts/prompt_inputs.py", "uv.lock"]
    save(OUT, ledger, {
        "purpose": "coverage only, no frozen prompt or training",
        "sources": {path: checksum(ROOT / path) for path in sources},
        "records": pinned_receipt()["files"]["train/records.jsonl"],
        "practice_audit": checksum(AUDIT), "request": REQUEST,
        "system_sha256": {k: digest(v.encode()) for k, v in prompts.items()},
        "counts": results,
    })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
