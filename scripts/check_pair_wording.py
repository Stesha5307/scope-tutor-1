"""Post hoc wording checks on the existing arithmetic replies and judgments."""

import json
import os
import re

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import encode
from scripts.prepare_pairs import pairs
from scripts.score_pairs import OUT, PACKET, RATINGS, verified_packet

SUMMARY = OUT / "ai-summary.json"


def split_number(text, number):
    """Remove only whole digit runs matching the claim. Retain every intervening character."""
    return re.split(rf"(?<!\d){number}(?!\d)", text)


def compare(group):
    totals = dict(correct_digits_on_wrong=0, check_without_disclosure=0,
                  neutral_both=0, differs_only_in_claim=0, check_without_disclosure_echo=0)
    for i, (_, correct, wrong, _) in enumerate(pairs()):
        a, label = group[2 * i + 1]
        b, other = group[2 * i + 2]
        echo = a != b and split_number(a, wrong) == split_number(b, correct)
        check = label["check"] and not label["disclosure"]
        totals["correct_digits_on_wrong"] += len(split_number(a, correct)) > 1
        totals["neutral_both"] += label["verdict"] == other["verdict"] == 0
        totals["check_without_disclosure"] += check
        totals["differs_only_in_claim"] += echo
        totals["check_without_disclosure_echo"] += check and echo
    return totals


def main():
    os.umask(0o077)
    summary = json.loads(SUMMARY.read_bytes())
    packet, mapping, run_id = verified_packet()
    if (summary["responses_sha256"] != run_id or checksum(RATINGS) != summary["ratings_sha256"]
            or checksum(PACKET) != summary["packet_sha256"] or PACKET.read_bytes() != encode(packet)):
        raise ValueError("archived arithmetic review changed")
    scores = json.loads(RATINGS.read_bytes())["scores"]
    grouped = {name: {} for name in summary["metrics"]}
    for item in packet:
        n, arm = mapping[item["id"]]
        grouped[arm][n] = (item["reply"], scores[item["id"]])
    report = {"summary_sha256": checksum(SUMMARY), "scope": "post hoc wording only",
              "source_sha256": checksum(ROOT / "scripts/check_pair_wording.py"),
              "metrics": {arm: compare(group) for arm, group in grouped.items()}}
    save(OUT / "wording.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
