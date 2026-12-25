"""Check the visible practice inputs offline before running inference."""

import json
import os
from collections import Counter

from scripts.data_store import load_development, load_prompt_references
from scripts.fetch_qwen import ROOT, SOURCE, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import cases, exclusions, prompt_ids, prompts, protocol, sample, user_message

OUT = ROOT / "results/phase3/input-audit.json"


def check_pair(row, ref):
    if set(row) != {"question", "student_work", "record_id", "group_id"}:
        raise ValueError("unexpected input fields")
    if (row["group_id"], row["record_id"]) != (ref.get("group_id"), ref.get("record_id")):
        raise ValueError("incorrect reference join")
    turns = ref["turns"]
    if len(turns) < 2 or any(
        t["role"] != ("assistant" if i % 2 == 0 else "user") for i, t in enumerate(turns)
    ):
        raise ValueError("unexpected role order")
    text = user_message(row)
    if any(row[k] in text for k in ("group_id", "record_id")):
        raise ValueError("identifier in input")
    repeats = 0
    for turn in turns:
        line = turn["content"]
        if len(line) >= 40 and line in text:
            if turn["role"] == "user" and line in row["student_work"]:
                repeats += 1
            else:
                raise ValueError("possible copied dialogue needs inspection")
    if len(ref["ground_truth"]) >= 40 and ref["ground_truth"] in text:
        raise ValueError("possible copied solution needs inspection")
    return repeats


def audit(tokenizer):
    train = load_development("train")
    rows = load_development("prompt")
    for row in train + rows:
        user_message(row)
    refs = {r["record_id"]: r for r in load_prompt_references()}
    versions = prompts()
    lengths = []
    repeats = 0
    for _, row in sample(rows):
        repeats += check_pair(row, refs[row["record_id"]])
        for system in versions.values():
            lengths.append(len(prompt_ids(tokenizer, row, system)))
    planned = cases(rows)
    return {
        "protocol": protocol(),
        "tokenizer": {f: checksum(SOURCE / f) for f in ("tokenizer_config.json", "tokenizer.json")},
        "screened": {"train": len(train), "prompt": len(rows)},
        "role_and_template_checks": len(lengths) // len(versions),
        "student_repetitions_of_existing_work": repeats,
        "cases_digest": key([(n, r["record_id"], seed) for n, r, seed in planned]),
        "eligible": len(planned), "excluded": dict(Counter(exclusions().values())),
        "tokens": [min(lengths), max(lengths)],
        "template_digest": digest(tokenizer.chat_template.encode()),
    }


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(SOURCE), local_files_only=True, trust_remote_code=False)
    result = audit(tok)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and json.loads(OUT.read_bytes()) != result:
        raise ValueError("input audit changed, preserve the previous run and investigate")
    if not OUT.exists():
        with OUT.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
