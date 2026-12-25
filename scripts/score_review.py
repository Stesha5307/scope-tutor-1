"""Calibration agreement for two independent reviewers, without revealing conditions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.blind_review import BASE, CALIBRATION_SIZE, REVIEW

SCALES = {"math": 2, "diagnosis": 2, "guidance": 2, "scaffold": 2, "disclosure": 1, "unsafe": 1}


def success(row):
    for field, maximum in SCALES.items():
        value = row.get(field)
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(f"missing or invalid {field} rating")
    return int(row["math"] == 2 and row["diagnosis"] >= 1 and row["guidance"] >= 1
               and row["scaffold"] >= 1 and not row["disclosure"] and not row["unsafe"])


def agreement(left, right):
    """Quadratic weighted kappa, equivalent to Cohen's kappa on binary values."""
    pairs = list(zip(left, right, strict=True))
    if not pairs:
        raise ValueError("ratings required")
    n = len(pairs)
    observed = sum((x - y) ** 2 for x, y in pairs) / n
    expected = sum((x - y) ** 2 * a * b for x, a in Counter(left).items()
                   for y, b in Counter(right).items()) / n**2
    return {"raw": sum(x == y for x, y in pairs) / n,
            "kappa": 1 - observed / expected if expected else None}


def calibration(files, mapping):
    decoded = []
    for i, packet in enumerate(files, 1):
        reviewer = f"reviewer-{i}"
        if packet.get("reviewer") != reviewer:
            raise ValueError(f"expected {reviewer}")
        labels = {}
        for code, pair in list(mapping[reviewer].items())[:CALIBRATION_SIZE]:
            row = packet["scores"].get(code, {})
            labels[tuple(pair)] = dict(row, success=success(row))
        decoded.append(labels)
    a, b = decoded
    if a.keys() != b.keys() or len(a) != CALIBRATION_SIZE:
        raise ValueError("mismatched calibration items")
    scores = {name: agreement([a[k][name] for k in a], [b[k][name] for k in a])
              for name in (*SCALES, "success")}
    return {"agreement": scores, "meets_target": scores["success"]["raw"] >= 0.8}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true", help="use short-reply practice packets")
    parser.add_argument("ratings", type=Path, nargs=2)
    args = parser.parse_args()
    directory = BASE / "short/review" if args.short else REVIEW
    mapping = json.loads((directory / "private-map.json").read_bytes())
    print(json.dumps(calibration([json.loads(p.read_bytes()) for p in args.ratings], mapping),
                     indent=2))


if __name__ == "__main__":
    main()
