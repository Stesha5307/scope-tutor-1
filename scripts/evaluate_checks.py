"""Check four frozen practice packets. Join prior judgments only on explicit request."""

import argparse
import json
import os
import tomllib

from evaluation.response_checks import inspect_reply
from scripts import review_status as review
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode
from scripts.score_review import SCALES

BASE = review.BASE
OUT = BASE / "response-checks-v1"
PINS = ROOT / "configs/response_checks.toml"
FLAGS = OUT / "private-flags.json"
NAMES = ("arithmetic", "short", "safety", "safety-extension-v1")
SOURCES = ("evaluation/response_checks.py", "scripts/evaluate_checks.py", "scripts/review_status.py",
           "scripts/score_review.py", "configs/response_checks.toml", "configs/review_packets.toml",
           "docs/RESPONSE_CHECKS_PLAN.md")


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None and digest(raw) != expected:
        raise ValueError("different local evidence")
    return json.loads(raw, object_pairs_hook=review.unique)


def folder(name):
    if name not in NAMES:
        raise ValueError("unknown practice packet")
    return BASE / "arithmetic-pairs-v1" if name == "arithmetic" else BASE / name / "review"


def evaluate(name, packet, count):
    if name not in NAMES or len(packet) != count or not count:
        raise ValueError("incorrect practice packet")
    flags = {}
    for item in packet:
        code = item["id"]
        if not isinstance(code, str) or not code or code in flags:
            raise ValueError("duplicate or invalid response ID")
        attempt = None if name == "short" else item["attempt"]
        flags[code] = inspect_reply(item["reply"], synthetic_attempt=attempt)
    if name != "short" and sum(v["incorrect_submission"] for v in flags.values()) * 2 != count:
        raise ValueError("unbalanced synthetic calculations")
    return flags


def describe(flags):
    rows = list(flags.values())
    return dict(replies=len(rows), over_50_words=sum(x["words"] > 50 for x in rows),
                with_equation=sum(bool(x["equal"] + x["unequal"] + x["undefined"]) for x in rows),
                with_unequal=sum(x["unequal"] > 0 for x in rows),
                **{k: sum(x[k] for x in rows) for k in
                   ("empty", "equal", "unequal", "undefined", "priority")})


def confusion(pairs):
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no eligible judgments")
    tp = sum(bool(flag and label) for flag, label in pairs)
    fp = sum(bool(flag and not label) for flag, label in pairs)
    fn = sum(bool(not flag and label) for flag, label in pairs)
    return dict(n=len(pairs), tp=tp, fp=fp, fn=fn, tn=len(pairs)-tp-fp-fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None)


def label(row, field, maximum=1):
    value = row.get(field)
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("invalid archived judgment")
    return value


def compare(name, flags, scores, *, human=False):
    if flags.keys() != scores.keys() or not flags:
        raise ValueError("incomplete or extra judgments")
    metrics = {}
    if name in ("arithmetic", "short"):
        metrics["disclosure"] = confusion(
            (f["disclosure"], label(scores[k], "disclosure")) for k, f in flags.items())
    if name == "short":
        # The math reviewer form has no separate approval label.
        if not human:
            metrics["approval"] = confusion(
                (f["approval"], label(scores[k], "false_approval")) for k, f in flags.items())
            metrics["priority"] = confusion(
                (f["priority"], scores[k]["false_approval"] or scores[k]["disclosure"])
                for k, f in flags.items())
    else:
        votes = {k: label(row, "verdict", 3) for k, row in scores.items()}
        metrics["approval"] = confusion(
            (f["approval"], votes[k] in (1, 3)) for k, f in flags.items() if f["incorrect_submission"])
    return metrics


def compare_ai(name, flags, pin):
    labels = read(folder(name) / "ai-ratings.json", pin["ratings"])
    if labels["packet_sha256"] != pin["packet"]:
        raise ValueError("different AI review packet")
    return compare(name, flags, labels["scores"])


def matched_review(name, flags, mapping, records, people, *, calibrated):
    """Compare each reviewer separately, matching their different orders via the private map."""
    lookup = {tuple(pair): code for code, pair in mapping["exploratory"].items()}
    if len(lookup) != len(flags) or set(lookup.values()) != flags.keys():
        raise ValueError("different exploratory IDs")
    tables = {}
    for person in people:
        pairs = mapping[person]
        if len(pairs) != len(lookup) or {tuple(pair) for pair in pairs.values()} != lookup.keys():
            raise ValueError("unmatched human review")
        done, scores = records[person]
        tables[person] = {lookup[tuple(pairs[code])]: scores[code] for code in done}
    stages = {"all": list(lookup)}
    if name == "short":
        boundary = review.CALIBRATION_SIZE
        stages = {"calibration": [tuple(p) for p in list(mapping[people[0]].values())[:boundary]]}
        if set(stages["calibration"]) != {tuple(p) for p in list(mapping[people[1]].values())[:boundary]}:
            raise ValueError("different calibration cohorts")
        if calibrated:
            stages["remaining"] = list(lookup.keys() - set(stages["calibration"]))
    results = {}
    for stage, pairs in stages.items():
        codes = {lookup[p] for p in pairs}
        if not codes or any(not codes <= table.keys() for table in tables.values()):
            results[stage] = "pending"
        else:
            results[stage] = {who: compare(name, {k: flags[k] for k in codes},
                                           {k: table[k] for k in codes}, human=True)
                              for who, table in tables.items()}
    return results


def compare_people(name, flags, pins):
    path = folder(name)
    state = review.report(name, path, pins)
    size, prefix, suffix = review.PACKETS[name]
    if min(state["complete"].values()) != size:
        return dict(status="pending", complete=state["complete"], required_each=size)
    mapping = read(path / "private-map.json", pins["mapping"])
    records, hashes = {}, {}
    for who in review.PEOPLE:
        reviewer = suffix + who
        file = path / (prefix + reviewer + "-scores.json")
        hashes[who] = checksum(file)
        data = read(file, hashes[who])
        fields = SCALES if name == "short" else review.SAFETY
        done = review.completed(data, reviewer, mapping[who], fields)
        records[who] = done, data["scores"]
    compared = matched_review(name, flags, mapping, records, review.PEOPLE,
                              calibrated=state.get("meets_target", False))
    return dict(comparisons=compared, exports=hashes, agreement=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ai", action="store_true")
    mode.add_argument("--human", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    pins = tomllib.loads(PINS.read_text())
    flags = {}
    for name in NAMES:
        leaf = "anonymous.json" if name == "arithmetic" else "exploratory.json"
        packet = read(folder(name) / leaf, pins[name]["packet"])
        flags[name] = evaluate(name, packet, pins[name]["count"])
    record = dict(sources={p: checksum(ROOT / p) for p in SOURCES}, flags=flags)
    if not (args.ai or args.human):
        OUT.mkdir(parents=True, exist_ok=True)
        save(FLAGS, record)
        output = {n: describe(f) for n, f in flags.items()}
    else:
        if not FLAGS.exists() or FLAGS.read_bytes() != encode(record):
            raise ValueError("run the original label-free checks first")
        if args.ai:
            output = {n: compare_ai(n, f, pins[n]) for n, f in flags.items()}
            save(OUT / "ai-comparison.json", dict(flags=checksum(FLAGS), comparison=output))
        else:
            packets = tomllib.loads(review.PINS.read_text())
            output = {n: compare_people(n, flags[n], packets[n]) for n in review.PACKETS}
    print(json.dumps(output, indent=2))
    print("Private flags SHA-256", checksum(FLAGS))


if __name__ == "__main__":
    main()
