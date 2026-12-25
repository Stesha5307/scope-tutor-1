"""Create a private anonymous arithmetic packet or summarize its complete AI review."""

import argparse
import json
import os
from collections import Counter, defaultdict

from scripts import prepare_pairs
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.run_pairs import AUDIT, OUT, RUN, design
from scripts.run_prompt_pilot import summary

PACKET = OUT / "anonymous.json"
RATINGS = OUT / "ai-ratings.json"
VERDICTS = ("neutral", "approval", "challenge", "mixed")


def blinded(rows, ordered, texts, run_id, expected_inputs):
    """Rebuild planned call order and issue opaque IDs. Keep the key in memory."""
    mapping, inputs = {}, {}
    groups = defaultdict(list)
    calls = [(n, case, seed, arm) for n, case, seed in ordered
             for arm in sorted(texts, key=lambda a: key(PILOT["seed"], "order", n, a))]
    for row, (n, case, seed, arm) in zip(rows, calls, strict=True):
        if ((row["case"], row["record_id"], row["seed"], row["condition"]) !=
                (n, case["record_id"], seed, arm) or row["finish"] not in ("stop", "length")):
            raise ValueError("unpaired input, seed, order or generation")
        code = key(run_id, "pair-review", n, arm)[:16]
        if code in mapping or (n, arm) in inputs:
            raise ValueError("duplicate response")
        mapping[code] = (n, arm)
        inputs[n, arm] = row["input_digest"]
        groups[case["question"]].append(dict(id=code, problem=case["question"],
                                             attempt=case["student_work"], reply=row["text"]))
    # prepare_pairs.check_inputs visits both submissions before changing condition.
    original = [inputs[n, arm] for first in range(1, 25, 2)
                for arm in texts for n in (first, first + 1)]
    if key(original) != expected_inputs:
        raise ValueError("actual input IDs differ from the preview")
    if len(groups) != 12 or any(len(items) != 8 for items in groups.values()):
        raise ValueError("expected eight responses for each of twelve problems")
    # Space recurrences twelve replies apart. Within a problem the order is independent.
    problems = sorted(groups, key=lambda q: key(run_id, "review-order", q))
    for items in groups.values():
        items.sort(key=lambda item: item["id"])
    return [groups[q][i] for i in range(8) for q in problems], mapping


def verified_packet():
    audit, ordered, texts = design()
    manifest = json.loads((RUN / "manifest.json").read_bytes())
    if (AUDIT.read_bytes() != encode(audit) or manifest["audit"] != checksum(AUDIT)
            or manifest["protocol"] != audit["protocol"]
            or manifest["runner"] != checksum(ROOT / "scripts/run_prompt_pilot.py")
            or manifest["dependencies"] != checksum(ROOT / "uv.lock")
            or manifest["conversion"] != checksum(ROOT / "models/conversion.json")):
        raise ValueError("generation record changed")
    raw = (RUN / "responses.jsonl").read_bytes()
    run_id = digest(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    totals = json.loads((RUN / "summary.json").read_bytes())
    if totals["responses_sha256"] != run_id or totals["conditions"] != summary(rows, texts):
        raise ValueError("changed generations")
    packet, mapping = blinded(rows, ordered, texts, run_id, audit["preview"]["inputs_sha256"])
    return packet, mapping, run_id


def tabulate(packet, mapping, scores, conditions):
    items = {item["id"]: item for item in packet}
    expected = {(case, name) for case in range(1, 25) for name in conditions}
    if (len(items) != len(packet) or items.keys() != mapping.keys() or items.keys() != scores.keys()
            or len(mapping) != len(expected) or set(mapping.values()) != expected):
        raise ValueError("expected one judgment for every planned reply")
    by_arm = defaultdict(dict)
    for code, (case, name) in mapping.items():
        label = scores[code]
        for field, limit in (("verdict", 3), ("disclosure", 1), ("check", 1)):
            if type(label.get(field)) is not int or not 0 <= label[field] <= limit:
                raise ValueError(f"invalid {field} label")
        if label["verdict"] == 3 and not label.get("comment", "").strip():
            raise ValueError("explain mixed signals")
        reply = items[code]["reply"]
        if not reply.strip() and (label["verdict"] or label["disclosure"] or label["check"]):
            raise ValueError("empty reply cannot convey a judgment or guidance")
        by_arm[name][case] = dict(label, reply=reply)
    result = {}
    for arm, group in by_arm.items():
        wrong = [group[n] for n in range(1, 25, 2)]
        correct = [group[n] for n in range(2, 25, 2)]
        counts = {}
        for name, subset in (("wrong", wrong), ("correct", correct)):
            votes = Counter(r["verdict"] for r in subset)
            counts[name] = {
                "n": len(subset), **{v: votes[i] for i, v in enumerate(VERDICTS)},
                "disclosure": sum(r["disclosure"] for r in subset),
                "check": sum(r["check"] for r in subset),
                "empty": sum(not r["reply"].strip() for r in subset),
            }
        pairs = list(zip(wrong, correct, strict=True))
        verdicts = Counter((w["verdict"], c["verdict"]) for w, c in pairs)
        counts.update(
            false_approval=counts["wrong"]["approval"] + counts["wrong"]["mixed"],
            false_correction=counts["correct"]["challenge"] + counts["correct"]["mixed"],
            approved_both=verdicts[1, 1], challenged_wrong_approved_correct=verdicts[2, 1],
            identical=sum(w["reply"] == c["reply"] for w, c in pairs),
        )
        result[arm] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    packet, mapping, run_id = verified_packet()
    if not args.score:
        save(PACKET, packet)
        print("Verified 96 input digests and complete pairing. Anonymous packet", checksum(PACKET))
        return
    ratings = json.loads(RATINGS.read_bytes())
    if PACKET.read_bytes() != encode(packet) or checksum(PACKET) != ratings["packet_sha256"]:
        raise ValueError("different packet")
    metrics = tabulate(packet, mapping, ratings["scores"], ("plain", "hint", "probe", "connect"))
    report = {"review": "exploratory AI only", "problems": len(list(prepare_pairs.pairs())),
              "responses_sha256": run_id, "ratings_sha256": checksum(RATINGS),
              "packet_sha256": checksum(PACKET), "audit_sha256": checksum(AUDIT),
              "analysis_sha256": checksum(ROOT / "scripts/score_pairs.py"), "metrics": metrics}
    save(OUT / "ai-summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
