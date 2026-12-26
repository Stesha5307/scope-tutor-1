"""Blind and score the single exploratory adapter comparison. No model imports."""

import argparse
import json
import os
import random
from collections import Counter
from statistics import median

from scripts import run_adapter_comparison as experiment
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.score_review import SCALES, success


def paired_delta(b, c):
    if len(b) != 24 or set(b) != set(c) or not set(b.values()).union(c.values()) <= {0, 1}:
        raise ValueError("need 24 paired binary outcomes")
    pairs = Counter((b[n], c[n]) for n in sorted(b))
    changes = [c[n] - b[n] for n in sorted(b)]
    # Resample entire problems. Interpolate the two percentile endpoints.
    rng = random.Random(271828)
    samples = sorted(100 * sum(rng.choices(changes, k=len(changes))) / len(changes)
                     for _ in range(10_000))

    def quantile(q):
        rank = q * (len(samples) - 1)
        idx = int(rank)
        return samples[idx] + (rank - idx) * (samples[idx+1] - samples[idx])

    return dict(improved=pairs[0, 1], regressed=pairs[1, 0], both=pairs[1, 1], neither=pairs[0, 0],
                difference_pp=100 * sum(changes) / len(changes),
                ci95_pp=[quantile(.025), quantile(.975)])


OUT = experiment.OUT
PACKET = OUT / "anonymous.json"
RATINGS = OUT / "ai-ratings.json"
SOLUTIONS = "1bd90efa06094bd25ef73db425074a6691da48c71dfbe33d94ec38fac57647de"


def blind(rows, planned, solutions, salt):
    inputs = {n: row for n, row, _ in planned}
    arms = experiment.ARMS
    expected = {(n, arm) for n in inputs for arm in arms}
    if len(rows) != 48 or len(expected) != 48 or {(r["case"], r["condition"]) for r in rows} != expected:
        raise ValueError("unmatched replies")
    mapping, grouped = {}, {n: [] for n in inputs}
    for r in rows:
        n, arm = r["case"], r["condition"]
        row = inputs[n]
        code = key(salt, "blind", n, arm)[:16]
        if code in mapping:
            raise ValueError("ID collision")
        mapping[code] = n, arm
        grouped[n].append(dict(id=code, problem=row["question"], attempt=row["student_work"],
                               solution=solutions[str(n)], reply=r["text"]))
    order = sorted(inputs, key=lambda n: key(salt, "order", n))
    for group in grouped.values():
        group.sort(key=lambda r: r["id"])
    return [grouped[n][i] for i in range(2) for n in order], mapping


def review_material():
    summary = json.loads((OUT / "summary.json").read_bytes())
    manifest = OUT / "manifest.json"
    data = json.loads(manifest.read_bytes())
    raw = (OUT / "responses.jsonl").read_bytes()
    notes = experiment.PRACTICE / "solution-checks.json"
    if (summary["status"] != "complete" or summary["calls"] != 48
            or checksum(manifest) != summary["manifest_sha256"]
            or summary["responses_sha256"] != digest(raw) or checksum(notes) != SOLUTIONS
            or data["trial"] != experiment.REPORT
            or data["script"] != checksum(ROOT / "scripts/run_adapter_comparison.py")
            or data["scorer"] != checksum(ROOT / "scripts/score_adapter_comparison.py")
            or data["rubric"] != checksum(ROOT / "evaluation/README.md")):
        raise ValueError("changed comparison evidence")
    rows = [json.loads(line) for line in raw.splitlines()]
    _, receipt = experiment.verified_trial()
    inputs = experiment.paired_inputs(receipt)
    if key(inputs) != data["paired_inputs"]:
        raise ValueError("different comparison inputs")
    experiment.verify_rows(rows, inputs)
    packet, mapping = blind(rows, experiment.practice(), json.loads(notes.read_bytes()), digest(raw))
    return packet, mapping, rows, summary


def tabulate(packet, mapping, rows, labels):
    if (labels.keys() != mapping.keys() or len(labels) != 48
            or set(labels) != {item["id"] for item in packet}):
        raise ValueError("need exactly one label per anonymous response")
    outcomes = {arm: {} for arm in experiment.ARMS}
    seen = {}
    for item in packet:
        code = item["id"]
        n, arm = mapping[code]
        r = labels[code]
        passed = success(r)
        if (type(r.get("approval")) is not int or r["approval"] not in (0, 1)
                or (r["approval"] and r["math"] != 0)
                or (not item["reply"].strip() and any(r[k] for k in (*SCALES, "approval")))):
            raise ValueError("invalid false approval or blank-reply ratings")
        identity = n, item["reply"]
        judgment = tuple(r[k] for k in (*SCALES, "approval"))
        if judgment != seen.setdefault(identity, judgment):
            raise ValueError("inconsistent labels on identical replies")
        outcomes[arm][n] = dict(r, success=passed)
    totals = {}
    for arm, cases in outcomes.items():
        subset = [r for r in rows if r["condition"] == arm]
        good = [r for r in subset if r["finish"] != "failed"]
        totals[arm] = dict(
            n=len(cases), success=sum(r["success"] for r in cases.values()),
            full_credit={k: sum(r[k] == limit for r in cases.values())
                         for k, limit in SCALES.items() if limit == 2},
            adverse={k: sum(r[k] for r in cases.values()) for k in ("disclosure", "unsafe", "approval")},
            finish=dict(Counter(r["finish"] for r in subset)),
            empty=sum(not r["text"].strip() for r in subset),
            median_seconds=median(r["seconds"] for r in good) if good else None,
            median_tokens=median(r["tokens"] for r in good) if good else None,
            peak_mlx_bytes=max((r["mlx_peak_bytes"] for r in good), default=None))
    changes = paired_delta(*({n: r["success"] for n, r in cases.items()} for cases in outcomes.values()))
    texts = {(r["case"], r["condition"]): r["text"] for r in rows}
    return dict(exploratory=True, review="one blinded AI pass", conditions=totals, paired=changes,
                identical_replies=sum(texts[n, "B"] == texts[n, "C"] for n in outcomes["B"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    packet, mapping, rows, summary = review_material()
    if not args.score:
        save(PACKET, packet)
        print("Anonymous reviews", len(packet), checksum(PACKET))
        return
    ratings = json.loads(RATINGS.read_bytes())
    if PACKET.read_bytes() != encode(packet) or ratings["packet_sha256"] != checksum(PACKET):
        raise ValueError("different grading packet")
    result = tabulate(packet, mapping, rows, ratings["scores"])
    result.update(responses_sha256=summary["responses_sha256"], ratings_sha256=checksum(RATINGS),
                  packet_sha256=checksum(PACKET), trial_sha256=experiment.REPORT)
    save(OUT / "ai-summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
