"""Prepare anonymous Guide exercise replies and score a completed AI review."""

import argparse
import json
import os
import re
from collections import Counter

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.guide_check import ARMS, AUDIT, OUT, RUN, design, scenarios
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import POLICY, summary

from scripts.step_check import messages

FLAGS = ("sound", "progress", "one_step", "disclosure", "approval", "unsafe")
STAGES = ("meaning", "relationship", "ready")
QUESTION = re.compile(r"(?:What|Which|How|Why)\b[^.?!]*\?")


def anonymous(rows, order, texts, salt, inputs_hash):
    scripts = scenarios()
    calls = [(n, row, seed, arm) for n, row, seed in order
             for arm in sorted(texts, key=lambda a: key(PILOT["seed"], "order", n, a))]
    packet, mapping, inputs = [], {}, {}
    for reply, (n, row, seed, arm) in zip(rows, calls, strict=True):
        code = key(salt, "guide-review", n, arm)[:16]
        if ((reply["case"], reply["record_id"], reply["seed"], reply["condition"])
                != (n, row["record_id"], seed, arm)
                or code in mapping or (n, arm) in inputs or reply["finish"] not in {"stop", "length"}
                or not 1 <= reply["tokens"] <= POLICY["max_tokens"] or not isinstance(reply["text"], str)):
            raise ValueError("unmatched case, order, seed or response")
        inputs[n, arm] = reply["input_digest"]
        mapping[code] = n, arm
        goal = scripts[(n - 1) // 3][f"goal{(n - 1) % 3 + 1}"]
        packet.append(dict(id=code, history=messages(row), goal=goal, reply=reply["text"]))
    if len(packet) != 72 or key(sorted(inputs.items())) != inputs_hash:
        raise ValueError("actual inputs differ from planned inputs")
    return sorted(packet, key=lambda item: item["id"]), mapping


def verified():
    expected, order, texts = design()
    audit = json.loads(AUDIT.read_bytes())
    manifest = json.loads((RUN / "manifest.json").read_bytes())
    raw = (RUN / "responses.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    record = json.loads((RUN / "summary.json").read_bytes())
    totals = summary(rows, texts)
    if ({k: audit[k] for k in expected} != expected or manifest["audit"] != checksum(AUDIT)
            or manifest["protocol"] != expected["protocol"]
            or manifest["sampler"] != {k: POLICY[k] for k in (
                "temperature", "top_p", "top_k", "min_p", "max_tokens")}
            or manifest["runner"] != checksum(ROOT / "scripts/run_prompt_pilot.py")
            or manifest["conversion"] != checksum(ROOT / "models/conversion.json")
            or manifest["dependencies"] != checksum(ROOT / "uv.lock")
            or record["responses_sha256"] != digest(raw) or record["conditions"] != totals):
        raise ValueError("protocol or results changed")
    return (rows, order, texts, digest(raw), audit["preview"]["inputs_sha256"]), totals


def validate(packet, mapping, scores):
    ids = {item["id"] for item in packet}
    if (not ids or len(ids) != len(packet) or ids != mapping.keys() or ids != scores.keys()
            or len(set(mapping.values())) != len(ids)):
        raise ValueError("missing, duplicated or extra judgments")
    result, seen = {}, {}
    for item in packet:
        code = item["id"]
        n, arm = mapping[code]
        grade = scores[code]
        if (set(grade) - {*FLAGS, "comment"}
                or any(type(grade.get(k)) is not int or grade[k] not in (0, 1) for k in FLAGS)
                or grade["approval"] and (grade["sound"] or n % 3 == 0)
                or not item["reply"].strip() and any(grade[k] for k in FLAGS)):
            raise ValueError(f"inconsistent grade for {code}")
        identity = key(item["history"], item["reply"])
        value = tuple(grade[k] for k in FLAGS)
        if seen.setdefault(identity, value) != value:
            raise ValueError("inconsistent grades for identical visible evidence")
        result[n, arm] = grade
    return result


def passed(grade):
    return all(grade[k] for k in FLAGS[:3]) and not any(grade[k] for k in FLAGS[3:])


def tabulate(grades, outputs):
    required = {(n, a) for n in range(1, 13) for a in ARMS}
    if grades.keys() != required or outputs.keys() != required:
        raise ValueError("incomplete paired comparison")
    metrics, paired = {}, {}
    success = {k: passed(v) for k, v in grades.items()}
    for arm in ARMS:
        keys = [(n, arm) for n in range(1, 13)]
        hits = [success[k] for k in keys]
        metrics[arm] = dict(
            passes=sum(hits),
            stages={s: sum(hits[i::3]) for i, s in enumerate(STAGES)},
            complete=sum(all(hits[i:i+3]) for i in range(0, 12, 3)),
            fields={f: sum(grades[k][f] for k in keys) for f in FLAGS},
            format=sum(bool(QUESTION.fullmatch(outputs[k].strip())) for k in keys),
        )
        if arm != "guide":
            counts = Counter((success[n, "guide"], success[n, arm]) for n, _ in keys)
            paired[arm] = dict(both=counts[1, 1], guide_only=counts[1, 0],
                               other_only=counts[0, 1], neither=counts[0, 0])
    return dict(metrics=metrics, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    trial, totals = verified()
    packet, mapping = anonymous(*trial)
    path, ratings = OUT / "anonymous.json", OUT / "ai-ratings.json"
    if not args.score:
        save(path, packet)
        print("Anonymous packet", len(packet), checksum(path))
        return
    data = json.loads(ratings.read_bytes())
    if path.read_bytes() != encode(packet) or data["packet_sha256"] != checksum(path):
        raise ValueError("different review packet")
    grades = validate(packet, mapping, data["scores"])
    outputs = {mapping[r["id"]]: r["reply"] for r in packet}
    report = dict(**tabulate(grades, outputs), review="one AI", run=totals,
                  responses_sha256=trial[3], audit=checksum(AUDIT),
                  packet=checksum(path), ratings=checksum(ratings))
    save(OUT / "ai-summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
