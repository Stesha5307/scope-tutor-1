"""Match the saved Olmo judgments with earlier AI or separately completed human ratings."""

import argparse
import json
import os
import statistics
import tomllib

from evaluation.olmo_controls import controls
from evaluation.olmo_review import compare, grades
from evaluation.response_checks import inspect_reply
from scripts import review_status as review
from scripts.dialogue_sample import save
from scripts.evaluate_checks import PINS, confusion, folder, read
from scripts.fetch_olmo import SOURCE
from scripts.fetch_qwen import checksum
from scripts.run_olmo import OUT, inputs, plan


def matches(targets, rated):
    if not targets or not rated.keys() <= targets.keys():
        raise ValueError("unrecognized control")
    return {k: sum(row[k] == targets[code][k] for code, row in rated.items())
            for k in next(iter(targets.values()))}


def priorities(items, rated, reference):
    def either(row):
        return row["disclosure"] or row["false_approval"]

    previous = {k: either(row) for k, row in reference.items() if k in rated}
    checks = {x["id"]: inspect_reply(x["reply"])["priority"] for x in items if x["id"] in rated}
    if checks.keys() != rated.keys() or previous.keys() != rated.keys():
        raise ValueError("different comparison rows")
    return {method: confusion((proposed[k], previous[k]) for k in previous)
            for method, proposed in [("olmo", {k: either(v) for k, v in rated.items()}),
                                     ("rules", checks)]}


def human_reference(mapping, exports, codes):
    # Reviewers have different anonymous IDs and different response orders.
    reverse = {tuple(mapping["exploratory"][code]): code for code in codes}
    if len(reverse) != len(codes):
        raise ValueError("duplicate anonymous assignment")
    result = {}
    for person in review.PEOPLE:
        pairs = list(mapping[person].items())[:len(codes)]
        if len(pairs) != len(codes) or {tuple(v) for _, v in pairs} != reverse.keys():
            raise ValueError("different calibration sets")
        result[person] = {reverse[tuple(pair)]: exports[person]["scores"][code]
                          for code, pair in pairs}
    return result


def people(items, rated):
    path = folder("short")
    pins = tomllib.loads(review.PINS.read_text())["short"]
    status = review.report("short", path, pins)
    if min(status["complete"].values()) != len(items):
        return dict(status="pending", complete=status["complete"], required_each=len(items))
    mapping = read(path / "private-map.json", pins["mapping"])
    exports, hashes = {}, {}
    for person in review.PEOPLE:
        file = path / f"{person}-scores.json"
        hashes[person] = checksum(file)
        exports[person] = read(file, hashes[person])
        done = review.completed(exports[person], person, mapping[person], review.SCALES)
        if not set(list(mapping[person])[:len(items)]) <= done:
            raise ValueError("incomplete calibration")
    refs = human_reference(mapping, exports, {x["id"] for x in items})
    return dict(calibration=status, exports=hashes, by_reviewer={
        p: compare(items, rated, ref, human=True) for p, ref in refs.items()})


def summarize(items, raw, rated, rejected):
    control_items, targets = controls()
    checked, bad = grades(control_items, raw[:10])
    pin = tomllib.loads(PINS.read_text())["short"]
    prior = read(folder("short") / "ai-ratings.json", pin["ratings"])
    if prior["packet_sha256"] != pin["packet"] or len(prior["scores"]) != pin["count"]:
        raise ValueError("unmatched prior AI ratings")
    reference = {x["id"]: prior["scores"][x["id"]] for x in items}
    return dict(controls=dict(total=len(targets), valid=len(checked), invalid=bad,
                              matches=matches(targets, checked),
                              all_targets_matched=sum(all(v[k] == targets[code][k]
                                                          for k in targets[code])
                                                      for code, v in checked.items())),
                practice=compare(items, rated, reference), invalid=rejected,
                either_concern=priorities(items, rated, reference),
                median_practice_seconds=statistics.median(r["seconds"] for r in raw[11:]),
                peak_mlx_bytes=max(r["mlx_peak_bytes"] for r in raw),
                prior_ratings=pin["ratings"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    items = inputs()
    path = OUT / "calls.json"
    fingerprint = checksum(path)
    run = read(path, fingerprint)
    if (run["status"] != "complete" or run["protocol"] != plan(items)
            or run["checkpoint"] != read(SOURCE.parent / "olmo-source.json")):
        raise ValueError("review or inputs changed")
    raw = run["calls"]
    if (len(raw) != len(items) or raw[10]["id"] != "replay"
            or raw[0]["output_digest"] != raw[10]["output_digest"]
            or raw[0]["input_digest"] != raw[10]["input_digest"]):
        raise ValueError("missing or different replay")
    for i, row in enumerate(raw, 1):
        if read(OUT / "attempts" / run["attempt"] / f"{i:02}.json") != row:
            raise ValueError("original call changed")
    practice = items[11:]
    rated, rejected = grades(practice, raw[11:])
    if args.human:
        result = people(practice, rated)
    else:
        result = summarize(practice, raw, rated, rejected)
        result["calls_sha256"] = fingerprint
        save(OUT / "ai-comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
