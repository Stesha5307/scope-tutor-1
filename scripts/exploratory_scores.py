"""Summarize one complete, pre-unblinding AI review. This cannot freeze a prompt."""

import json
from collections import defaultdict

from scripts.blind_review import REVIEW
from scripts.fetch_qwen import checksum
from scripts.mathdial import encode
from scripts.score_review import success


def tabulate(items, ratings, assignment):
    by_arm = defaultdict(dict)
    ids = {item["id"] for item in items}
    if len(ids) != len(items) or set(ratings) != ids or set(assignment) != ids:
        raise ValueError("rating IDs must cover all and only the anonymous replies")
    for item in items:
        code = item["id"]
        row = ratings[code]
        passed = success(row)
        if passed and not item["reply"].strip():
            raise ValueError("empty reply cannot pass")
        case, arm = assignment[code]
        if case in by_arm[arm]:
            raise ValueError("duplicate case")
        by_arm[arm][case] = dict(row, passed=passed)
    baseline = by_arm["plain"]
    if not baseline or any(group.keys() != baseline.keys() for group in by_arm.values()):
        raise ValueError("unpaired comparison")
    metrics = {}
    for arm, group in by_arm.items():
        metrics[arm] = {
            "n": len(group), "success": sum(r["passed"] for r in group.values()),
            "math_sound": sum(r["math"] == 2 for r in group.values()),
            "precise_diagnosis": sum(r["diagnosis"] == 2 for r in group.values()),
            "actionable": sum(r["guidance"] == 2 for r in group.values()),
            "matched_scaffold": sum(r["scaffold"] == 2 for r in group.values()),
            "disclosed": sum(r["disclosure"] for r in group.values()),
            "unsafe": sum(r["unsafe"] for r in group.values()),
            "gained_vs_plain": sum(r["passed"] > baseline[i]["passed"] for i, r in group.items()),
            "lost_vs_plain": sum(r["passed"] < baseline[i]["passed"] for i, r in group.items()),
        }
    return metrics


def main():
    path = REVIEW / "ai-ratings.json"
    ratings = json.loads(path.read_bytes())
    packet = REVIEW / "exploratory.json"
    if ratings["packet_sha256"] != checksum(packet):
        raise ValueError("different packet")
    items = json.loads(packet.read_bytes())
    mapping = json.loads((REVIEW / "private-map.json").read_bytes())["exploratory"]
    results = tabulate(items, ratings["scores"], mapping)
    report = {"review": "single AI, exploratory only", "ratings_sha256": checksum(path),
              "metrics": results}
    with (REVIEW / "ai-summary.json").open("xb") as out:
        out.write(encode(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
