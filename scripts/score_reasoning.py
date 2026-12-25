"""Match a tutor reply to one of two possible mistakes, without showing its source."""

import argparse
import json
import os
from collections import Counter

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode
from scripts.reasoning_pairs import AUDIT, OUT, RUN, design, planned, problems
from scripts.run_prompt_pilot import summary
from scripts.score_pairs import blinded

PACKET = OUT / "anonymous.json"
RATINGS = OUT / "ai-ratings.json"
FOCUS = ("neither", "reasoning", "copy", "both")
FLAGS = ("step", "disclosure", "approval")


def alternatives(items, plan):
    candidates = {}
    for (_, left, _), (_, right, _) in zip(plan[::2], plan[1::2], strict=True):
        if left["question"] != right["question"] or left["question"] in candidates:
            raise ValueError("unpaired problem")
        candidates[left["question"]] = dict(reasoning=left["student_work"], copy=right["student_work"])
    # Do not project the actual 'attempt' from the underlying single-submission packet.
    return [dict(id=x["id"], problem=x["problem"], reply=x["reply"], **candidates[x["problem"]])
            for x in items]


def verified():
    protocol, order, texts = design()
    audit = json.loads(AUDIT.read_bytes())
    manifest = json.loads((RUN / "manifest.json").read_bytes())
    if (manifest["audit"] != checksum(AUDIT) or audit["protocol"] != protocol
            or manifest["protocol"] != protocol
            or manifest["runner"] != protocol["sources"]["scripts/run_prompt_pilot.py"]
            or manifest["conversion"] != checksum(ROOT / "models/conversion.json")
            or manifest["dependencies"] != protocol["sources"]["uv.lock"]):
        raise ValueError("changed run or inputs")
    raw = (RUN / "responses.jsonl").read_bytes()
    run_id = digest(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    record = json.loads((RUN / "summary.json").read_bytes())
    if record["responses_sha256"] != run_id or record["conditions"] != summary(rows, texts):
        raise ValueError("changed generations")
    items, mapping = blinded(rows, order, texts, run_id, audit["preview"]["inputs_sha256"])
    return alternatives(items, planned()), mapping, run_id, texts, record["conditions"]


def validate(packet, labels):
    ids = {item["id"] for item in packet}
    if not packet or len(ids) != len(packet) or ids != labels.keys():
        raise ValueError("score all and only the anonymous replies")
    seen = {}
    for i, item in enumerate(packet):
        row = labels[item["id"]]
        if (row.get("focus") not in FOCUS or
                any(type(row.get(k)) is not int or row[k] not in (0, 1) for k in FLAGS)):
            raise ValueError(f"invalid score at position {i}")
        judgment = tuple(row[k] for k in ("focus", *FLAGS))
        if not item["reply"].strip() and judgment != ("neither", 0, 0, 0):
            raise ValueError("empty response must fail")
        identity = (item["problem"], item["reply"])
        previous = seen.setdefault(identity, (judgment, i))
        if previous[0] != judgment:
            raise ValueError(f"check identical anonymous positions {previous[1]} and {i}")


def tabulate(packet, mapping, labels, arms):
    validate(packet, labels)
    expected = {(n, arm) for n in range(1, 25) for arm in arms}
    if (mapping.keys() != labels.keys() or len(mapping) != len(expected)
            or set(mapping.values()) != expected):
        raise ValueError("expected every submission once per condition")
    table = {}
    for item in packet:
        code = item["id"]
        row = labels[code]
        n, arm = mapping[code]
        matched = row["focus"] == ("reasoning" if n % 2 else "copy")
        guided = bool(matched and row["step"] and not row["approval"] and not row["disclosure"])
        table[n, arm] = dict(row, matched=matched, guided=guided, reply=item["reply"])
    report = {}
    for arm in arms:
        pairs = [(table[i, arm], table[i+1, arm]) for i in range(1, 25, 2)]
        metrics = {
            "both_matched": sum(a["matched"] and b["matched"] for a, b in pairs),
            "both_guided": sum(a["guided"] and b["guided"] for a, b in pairs),
            "identical": sum(a["reply"] == b["reply"] for a, b in pairs),
        }
        for j, target in enumerate(("reasoning", "copy")):
            rows = [pair[j] for pair in pairs]
            focuses = Counter(r["focus"] for r in rows)
            metrics[target] = {
                "n": len(rows), "focus": {k: focuses[k] for k in FOCUS},
                **{k: sum(r[k] for r in rows) for k in (*FLAGS, "matched", "guided")},
            }
        metrics["by_family"] = {}
        for (family, *_), (a, b) in zip(problems(), pairs, strict=True):
            counts = metrics["by_family"].setdefault(family, dict(reasoning=0, copy=0, both=0))
            counts["reasoning"] += a["matched"]
            counts["copy"] += b["matched"]
            counts["both"] += a["matched"] and b["matched"]
        report[arm] = metrics
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    packet, mapping, run_id, texts, totals = verified()
    if not args.score:
        save(PACKET, packet)
        print(len(packet), "anonymous replies. Packet SHA-256", checksum(PACKET))
        return
    ratings = json.loads(RATINGS.read_bytes())
    if PACKET.read_bytes() != encode(packet) or ratings["packet_sha256"] != checksum(PACKET):
        raise ValueError("changed packet")
    metrics = tabulate(packet, mapping, ratings["scores"], texts)
    for arm, counts in metrics.items():
        counts["capped"] = totals[arm]["finish"].get("length", 0)
        counts["empty"] = totals[arm]["empty"]
    result = {"review": "exploratory AI only", "problem_pairs": 12, "metrics": metrics,
              "responses_sha256": run_id, "packet_sha256": checksum(PACKET),
              "ratings_sha256": checksum(RATINGS), "audit_sha256": checksum(AUDIT),
              "sources": {p: checksum(ROOT / p) for p in
                          ("scripts/score_reasoning.py", "scripts/score_pairs.py")}}
    save(OUT / "ai-summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
