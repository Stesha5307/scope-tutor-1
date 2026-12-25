"""Unblind a complete short-reply AI review and test the completion criterion."""

import json
import os
from collections import Counter

from scripts.exploratory_scores import tabulate
from scripts.fetch_qwen import checksum
from scripts.mathdial import encode, key
from scripts.short_study import AUDIT, OUT, PLAN, RUN, planned_cases, versions

REVIEW = OUT / "review"


def completion(responses, conditions, limits):
    capped, empty, total, words = (Counter() for _ in range(4))
    for row in responses:
        name = row["condition"]
        if row["finish"] not in {"length", "stop"} or name not in conditions:
            raise ValueError("unexpected condition or stop")
        size = len(row["text"].split())
        total[name] += 1
        empty[name] += int(not size)
        capped[name] += int(row["finish"] == "length")
        words[name] += int(0 < size <= limits["word_target"])
    if set(total) != set(conditions) or len(set(total.values())) != 1 or not responses:
        raise ValueError("unbalanced responses")
    ok = (sum(empty.values()) <= limits["max_empty"]
          and max(capped.values()) <= limits["max_capped_per_condition"]
          and sum(capped.values()) / len(responses) <= limits["max_fraction_capped"])
    return {"meets_target": ok, "empty": dict(empty), "capped": dict(capped),
            "within_word_target": dict(words)}


def validate(items, scores, mapping, responses, plan, run_id):
    expected = {(case, name): (row["record_id"], seed)
                for case, row, seed in plan for name in versions()}
    actual = {(r["case"], r["condition"]): (r["record_id"], r["seed"]) for r in responses}
    if not expected or expected != actual or len(responses) != len(actual):
        raise ValueError("unpaired comparison")
    replies = {(r["case"], r["condition"]): r["text"] for r in responses}
    if len(replies) != len(items):
        raise ValueError("missing replies")
    for item in items:
        code = item["id"]
        pair = tuple(mapping[code])
        if key(run_id, "exploratory", *pair)[:16] != code or item["reply"] != replies[pair]:
            raise ValueError("changed reply or condition mapping")
        approval = scores[code]["false_approval"]
        if type(approval) is not int or approval not in (0, 1) or (approval and scores[code]["math"]):
            raise ValueError("false approval must be binary and implies incorrect math")


def main():
    os.umask(0o077)
    path = REVIEW / "ai-ratings.json"
    ratings = json.loads(path.read_bytes())
    packet = REVIEW / "exploratory.json"
    if ratings["packet_sha256"] != checksum(packet):
        raise ValueError("different packet")
    items = json.loads(packet.read_bytes())
    scores = ratings["scores"]
    if len(items) != len(scores) or set(scores) != {item["id"] for item in items}:
        raise ValueError("score every anonymous reply before unblinding")
    run_id = checksum(RUN / "responses.jsonl")
    if run_id != json.loads((RUN / "summary.json").read_bytes())["responses_sha256"]:
        raise ValueError("responses changed")
    mapping = json.loads((REVIEW / "private-map.json").read_bytes())["exploratory"]
    rows = [json.loads(line) for line in (RUN / "responses.jsonl").read_bytes().splitlines()]
    plan = planned_cases(json.loads(AUDIT.read_bytes()))
    validate(items, scores, mapping, rows, plan, run_id)
    metrics = tabulate(items, scores, mapping)
    for arm, results in metrics.items():
        results["false_approval"] = sum(scores[code]["false_approval"]
                                        for code, (_, label) in mapping.items() if label == arm)
    report = {"review": "single AI, exploratory only", "ratings_sha256": checksum(path),
              "responses_sha256": run_id, "metrics": metrics,
              "completion": completion(rows, versions(), PLAN["completion"])}
    with (REVIEW / "ai-summary.json").open("xb") as handle:
        handle.write(encode(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
