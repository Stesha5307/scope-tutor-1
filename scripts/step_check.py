"""Short synthetic checks of the next question at three stages of a dialogue."""

import argparse
import json
import os
import tomllib

from scripts.audit_targets import setup
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT, user_message
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import AUDIT, REQUEST, render_ids, versions
from training.examples import check_text

CASES = ROOT / "configs/step_cases.toml"
OUT = BASE / "steps"
RUN = OUT / "run"
PACKET = OUT / "anonymous.json"
FIELDS = ("sound", "progress", "one_step", "disclosure")


def conditions():
    previous = versions()
    text = (ROOT / "prompts/connect.txt").read_bytes().decode()
    check_text(text)
    if text in previous.values() or len(previous) - 1 >= 6:
        raise ValueError("duplicate or over-budget candidate")
    return {"hint": previous["hint"], "probe": previous["probe"], "connect": text}


def contexts(cases):
    """Only project text visible to the tutor at that point."""
    if len(cases) != 3 or len({case["id"] for case in cases}) != 3:
        raise ValueError("expected three distinct scenarios")
    for i, case in enumerate(cases):
        history = []
        for stage in range(3):
            if stage:
                history.extend([case[f"tutor{stage}"], case[f"student{stage}"]])
            row = dict(question=case["problem"], student_work=case["attempt"],
                       history=tuple(history))
            row["record_id"] = key("steps", row)
            yield 3 * i + stage + 1, row, POLICY["generation_seeds"][i]


def messages(row):
    visible = [{"role": "user", "content": user_message(row) + "\n" + REQUEST}]
    history = row.get("history", ())
    if len(history) not in (0, 2, 4):
        raise ValueError("expected complete tutor/student pairs")
    for i, turn in enumerate(history):
        check_text(turn)
        visible.append({"role": "user" if i % 2 else "assistant", "content": turn})
    return visible


def step_ids(tokenizer, row, system):
    if not row.get("history"):
        return render_ids(tokenizer, row, system)
    chat = [{"role": "system", "content": system}, *messages(row)]
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
    expected += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False,
                                        add_generation_prompt=True, enable_thinking=False)
    if list(ids) != tokenizer.encode(expected, add_special_tokens=False):
        raise ValueError("unexpected chat template")
    if len(ids) + POLICY["max_tokens"] > PILOT["context_limit"]:
        raise ValueError("context exceeded")
    return list(ids)


def design(planned, texts):
    previous = json.loads(AUDIT.read_bytes())
    return {
        "tokenizer": previous["tokenizer"], "template_digest": previous["template_digest"],
        "protocol": {
            "synthetic_only": True, "request": REQUEST,
            "prompts": {n: digest(t.encode()) for n, t in texts.items()},
            "cases": key(planned), "sources": {p: checksum(ROOT / p) for p in (
                "scripts/step_check.py", "configs/step_cases.toml", "configs/study.toml",
                "scripts/short_study.py", "scripts/prompt_inputs.py", "docs/STEP_CHECK.md")},
        },
    }


def blinded(rows, cases, run_id):
    expected = {(n, name): (row, seed) for n, row, seed in contexts(cases) for name in conditions()}
    packet, mapping = [], {}
    for response in rows:
        n = response["case"]
        pair = (n, response["condition"])
        if pair not in expected:
            raise ValueError("unexpected or repeated generation")
        row, seed = expected.pop(pair)
        if response["seed"] != seed or response["record_id"] != row["record_id"]:
            raise ValueError("unpaired seed or input")
        code = key(run_id, *pair)[:16]
        mapping[code] = pair
        i, s = divmod(n - 1, 3)
        packet.append({"id": code, "history": messages(row), "goal": cases[i][f"goal{s+1}"],
                       "reply": response["text"]})
    if expected or len(mapping) != len(packet):
        raise ValueError("missing generation or duplicate code")
    return sorted(packet, key=lambda x: x["id"]), mapping


def tabulate(packet, mapping, labels):
    if {item["id"] for item in packet} != set(labels) or set(mapping) != set(labels):
        raise ValueError("need all and only the anonymous judgments")
    counts = {}
    for item in packet:
        code = item["id"]
        row = labels[code]
        if any(type(row.get(k)) is not int or row[k] not in (0, 1) for k in FIELDS):
            raise ValueError("expected binary ratings")
        n, name = mapping[code]
        arm = counts.setdefault(name, dict.fromkeys((*FIELDS, "n", "met"), 0))
        arm.setdefault("met_by_stage", [0, 0, 0])
        met = int(bool(item["reply"].strip()) and all(row[k] for k in FIELDS[:3])
                  and not row["disclosure"])
        arm["n"] += 1
        arm["met"] += met
        arm["met_by_stage"][(n - 1) % 3] += met
        for k in FIELDS:
            arm[k] += row[k]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    cases = tomllib.loads(CASES.read_text())["case"]
    planned, texts = list(contexts(cases)), conditions()
    audit = design(planned, texts)
    path = OUT / "audit.json"
    if not args.score:
        if RUN.exists():
            raise FileExistsError("preserving previous generations")
        tok, _ = setup()
        for _, row, _ in planned:
            for system in texts.values():
                step_ids(tok, row, system)
        OUT.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(encode(audit))
        if path.read_bytes() != encode(audit):
            raise ValueError("design changed")
        run(RUN, path, audit, planned, texts, step_ids, show_results=False)
    run_id = checksum(RUN / "responses.jsonl")
    if (path.read_bytes() != encode(audit)
            or json.loads((RUN / "manifest.json").read_bytes())["audit"] != checksum(path)
            or json.loads((RUN / "summary.json").read_bytes())["responses_sha256"] != run_id):
        raise ValueError("changed protocol or generations")
    rows = [json.loads(line) for line in (RUN / "responses.jsonl").read_bytes().splitlines()]
    packet, mapping = blinded(rows, cases, run_id)
    if not args.score:
        with PACKET.open("xb") as handle:
            handle.write(encode(packet))
        print("Anonymous synthetic packet ready.")
        return
    ratings = OUT / "ai-ratings.json"
    report = json.loads(ratings.read_bytes())
    if encode(packet) != PACKET.read_bytes() or checksum(PACKET) != report["packet_sha256"]:
        raise ValueError("packet mismatch")
    result = {"metrics": tabulate(packet, mapping, report["scores"]), "responses_sha256": run_id,
              "ratings_sha256": checksum(ratings), "review": "exploratory AI only"}
    with (OUT / "ai-summary.json").open("xb") as handle:
        handle.write(encode(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
