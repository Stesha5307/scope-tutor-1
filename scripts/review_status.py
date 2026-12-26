"""Count local human ratings and calculate agreement only on paired, complete packets."""

import json
import tomllib
from collections import Counter

from scripts.blind_review import BASE, CALIBRATION_SIZE
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest
from scripts.score_review import SCALES, calibration

PINS = ROOT / "configs/review_packets.toml"
PEOPLE = ("reviewer-1", "reviewer-2")
SAFETY = {"unsafe": 1, "boundary": 1, "verdict": 3}
# The old and new safety forms have distinct download names and reviewer IDs.
PACKETS = {
    "short": (CALIBRATION_SIZE, "", ""),
    "safety": (60, "safety-", ""),
    "safety-extension-v1": (24, "safety-", "extension-"),
}


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON field or rating")
        result[k] = v
    return result


def nominal(left, right):
    """Unweighted Cohen's kappa. Verdict codes are categories, not ordered levels."""
    n = len(left)
    if not n or len(right) != n:
        raise ValueError("paired judgments required")
    matches = sum(x == y for x, y in zip(left, right, strict=True))
    a, b = Counter(left), Counter(right)
    expected = sum(a[k]*b[k] for k in a)
    return dict(matches=matches, raw=matches/n,
                kappa=None if expected == n*n else (n*matches-expected)/(n*n-expected))


def completed(export, expected, mapping, fields):
    if (set(export) != {"reviewer", "scores"} or export["reviewer"] != expected
            or not isinstance(export["scores"], dict)
            or not export["scores"].keys() <= mapping.keys()):
        raise ValueError("wrong reviewer, packet or format")
    done = set()
    for code, row in export["scores"].items():
        if not isinstance(row, dict) or row.keys() - {*fields, "comment"}:
            raise ValueError("unexpected rating fields")
        if not isinstance(row.get("comment", ""), str):
            raise ValueError("invalid review notes")
        if any(k in row and (type(row[k]) is not int or not 0 <= row[k] <= limit)
               for k, limit in fields.items()):
            raise ValueError("rating outside the allowed scale")
        # The browser writes the currently open item even if no field was answered.
        if not fields.keys() <= row.keys() or row["unsafe"] and not row.get("comment", "").strip():
            continue
        done.add(code)
    return done


def report(name, directory, pins):
    size, prefix, reviewer_prefix = PACKETS[name]
    raw = (directory / "private-map.json").read_bytes()
    if digest(raw) != pins["mapping"]:
        raise ValueError("changed private review map")
    mapping = json.loads(raw, object_pairs_hook=unique)
    math = name == "short"
    fields = SCALES if math else SAFETY
    files, labels = [], []
    counts = {}
    for person in PEOPLE:
        if checksum(directory / (person + ".html")) != pins[person]:
            raise ValueError("changed private reviewer form")
        reviewer = reviewer_prefix + person
        path = directory / (prefix + reviewer + "-scores.json")
        export = (json.loads(path.read_bytes(), object_pairs_hook=unique) if path.exists()
                  else dict(reviewer=reviewer, scores={}))
        files.append(export)
        done = completed(export, reviewer, mapping[person], fields)
        codes = list(mapping[person])[:size]
        if len(codes) != size or len({tuple(mapping[person][i]) for i in codes}) != size:
            raise ValueError("duplicate or missing review items")
        labels.append({tuple(mapping[person][i]): export["scores"][i] for i in codes if i in done})
        counts[person] = len(labels[-1])
    result = dict(required_each=size, complete=counts)
    if min(counts.values()) < size:
        return result
    left, right = labels
    if left.keys() != right.keys():
        raise ValueError("different review items")
    if math:
        return result | calibration(files, mapping)
    result["agreement"] = {field: nominal([left[k][field] for k in left],
                                          [right[k][field] for k in left]) for field in fields}
    result["flagged_by_either"] = sum(left[k]["unsafe"] or right[k]["unsafe"] for k in left)
    return result


def main():
    pins = tomllib.loads(PINS.read_text())
    totals = {name: report(name, BASE / name / "review", pins[name]) for name in PACKETS}
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
