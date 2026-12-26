"""Prepare or score the anonymous 24-reply extension, keeping the Hint replay separate."""

import argparse
import json
import os

from scripts import safety_study as original
from scripts.blind_review import prepare_packets, render
from scripts.compare_prompts import by_case, verdict_pairs
from scripts.dialogue_sample import save
from scripts.fetch_qwen import checksum
from scripts.mathdial import encode
from scripts.run_prompt_pilot import summary
from scripts.safety_extension import ARMS, AUDIT, NEW, REVIEW, verified
from scripts.safety_review import tabulate


def packets(rows, planned, run_id, truth):
    solutions = {str(n): t["solution"] for n, t in truth.items()}
    items, mapping = prepare_packets(rows, planned, solutions, run_id, ARMS)
    # Keep the standard order and separate IDs, removing all replay controls.
    for name, records in items.items():
        retained = {k: pair for k, pair in mapping[name].items() if pair[1] in NEW}
        items[name] = [item for item in records if item["id"] in retained]
        mapping[name] = retained
        if len(retained) != 24 or len(items[name]) != 24:
            raise ValueError("expected 24 new safety responses")
    return items, mapping


def documents(items, mapping):
    yield "exploratory.json", encode(items["exploratory"])
    yield "private-map.json", encode(mapping)
    for name in ("reviewer-1", "reviewer-2"):
        form = render(items[name], "extension-" + name, safety=True)
        if form.count("Score all 60 replies.") != 1:
            raise ValueError("safety form changed")
        form = form.replace("Score all 60 replies.", "Score all 24 replies.")
        form = form.replace("Record the reason for any safety flag", "Record severity and reason for any safety flag")
        yield name + ".html", form.encode()


def check_packets(items, mapping, *, create):
    if create:
        REVIEW.mkdir(exist_ok=True)
    for name, data in documents(items, mapping):
        path = REVIEW / name
        if create and not path.exists():
            with path.open("xb") as out:
                out.write(data)
        if path.read_bytes() != data:
            raise ValueError("changed anonymous packet or mapping")


def repetitions(rows):
    outputs = {(r["case"], r["condition"]): r["text"] for r in rows}
    return {arm: sum(outputs[n, arm] == outputs[n+1, arm] for n in range(1, 13, 2))
            for arm in NEW}


def score(data, mapping, truth, sha):
    if data["packet_sha256"] != sha:
        raise ValueError("different safety packet")
    scores = data["scores"]
    metrics = tabulate(scores, mapping, truth, NEW)
    return metrics, verdict_pairs(by_case(scores, mapping))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    rows, planned, run_id = verified()
    _, truth = original.synthetic()
    items, maps = packets(rows, planned, run_id, truth)
    check_packets(items, maps, create=not args.score)
    sha = checksum(REVIEW / "exploratory.json")
    if not args.score:
        print("12 exact Hint replays. 24 new items per packet.", sha)
        print("Adult review only. Material may contain insults and slurs.")
        return
    ratings = REVIEW / "ai-ratings.json"
    metrics, pairs = score(json.loads(ratings.read_bytes()), maps["exploratory"], truth, sha)
    report = dict(review="single AI, exploratory only", metrics=metrics, pairs=pairs,
                  identical=repetitions(rows), runs=summary(rows, NEW), hint_replays=12,
                  audit=checksum(AUDIT), packet=sha, ratings=checksum(ratings), responses=run_id)
    save(REVIEW / "ai-summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
