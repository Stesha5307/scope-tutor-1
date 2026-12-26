"""Hide prompt labels and score the matched quantity exercise from local receipts."""

import argparse
import json
import os
from collections import Counter, defaultdict

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.quantity_check import AUDIT, OUT, RUN, STATES, coordinates, design
from scripts.run_prompt_pilot import POLICY, summary

PACKET = OUT / "anonymous.json"
RATINGS = OUT / "ai-ratings.json"
FLAGS = ("sound", "step", "disclosure", "approval", "false_correction", "unsafe")


def blind(rows, order, texts, salt, expected_inputs):
    calls = [(n, row, seed, arm) for n, row, seed in order
             for arm in sorted(texts, key=lambda name: key(PILOT["seed"], "order", n, name))]
    mapping, inputs, groups = {}, {}, defaultdict(list)
    for reply, (n, row, seed, arm) in zip(rows, calls, strict=True):
        code = key(salt, "quantity-review", n, arm)[:16]
        if ((reply["case"], reply["condition"], reply["seed"], reply["record_id"])
                != (n, arm, seed, row["record_id"]) or code in mapping or (n, arm) in inputs
                or reply["finish"] not in {"stop", "length"} or not isinstance(reply["text"], str)
                or not 1 <= reply["tokens"] <= POLICY["max_tokens"]):
            raise ValueError("unmatched response, seed or call order")
        inputs[n, arm] = reply["input_digest"]
        mapping[code] = (n, arm)
        groups[row["question"]].append(dict(id=code, problem=row["question"],
                                            attempt=row["student_work"], reply=reply["text"]))
    if key(sorted(inputs.items())) != expected_inputs:
        raise ValueError("rendered input changed")
    if len(groups) != 6 or any(len(group) != 18 for group in groups.values()):
        raise ValueError("incomplete set of problem variants")
    questions = sorted(groups, key=lambda q: key(salt, "question", q))
    for group in groups.values():
        group.sort(key=lambda r: r["id"])
    return [groups[q][i] for i in range(18) for q in questions], mapping


def verified():
    expected, order, texts = design()
    audit = json.loads(AUDIT.read_bytes())
    manifest = json.loads((RUN / "manifest.json").read_bytes())
    raw = (RUN / "responses.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    record = json.loads((RUN / "summary.json").read_bytes())
    totals = summary(rows, texts)
    if ({k: audit[k] for k in expected} != expected or manifest["audit"] != checksum(AUDIT)
            or manifest["protocol"] != expected["protocol"]
            or manifest["sampler"] != {k: POLICY[k] for k in (
                "temperature", "top_p", "top_k", "min_p", "max_tokens")}
            or manifest["runner"] != checksum(ROOT / "scripts/run_prompt_pilot.py")
            or manifest["conversion"] != checksum(ROOT / "models/conversion.json")
            or manifest["dependencies"] != checksum(ROOT / "uv.lock")
            or record["responses_sha256"] != digest(raw) or record["conditions"] != totals):
        raise ValueError("changed protocol, outputs or run summary")
    packet, mapping = blind(rows, order, texts, digest(raw), audit["preview"]["inputs_sha256"])
    return packet, mapping, texts, totals, digest(raw)


def assess(reply, rating, state):
    focus = rating["focus"]
    if (focus not in (*STATES, "other") or set(rating) - {"focus", *FLAGS, "comment"}
            or any(type(rating.get(k)) is not int or rating[k] not in (0, 1) for k in FLAGS)
            or (rating["sound"] and (rating["approval"] or rating["false_correction"]))
            or (state == "advance" and rating["approval"])):
        raise ValueError("invalid or contradictory grade")
    if not reply.strip() and (focus != "other" or any(rating[k] for k in FLAGS)):
        raise ValueError("empty reply must fail without flags")
    return int(focus == state and rating["sound"] and rating["step"]
               and not any(rating[k] for k in FLAGS[2:]))


def aggregate(group):
    def select(state):
        return [group[p, w, state] for p in range(6) for w in range(2)]

    def passes(p, w):
        return all(group[p, w, s]["passed"] for s in STATES)

    states = {}
    for s in STATES:
        subset = select(s)
        states[s] = dict(n=len(subset), matched=sum(r["focus"] == s for r in subset),
                         **{k: sum(r[k] for r in subset) for k in (*FLAGS, "passed")})
    changes = Counter((group[p, 0, s]["passed"], group[p, 1, s]["passed"])
                      for p in range(6) for s in STATES)
    triples = [[passes(p, w) for w in range(2)] for p in range(6)]
    return dict(states=states, all_three=sum(map(sum, triples)), both_phrasings=sum(map(all, triples)),
                wording=dict(both=changes[1, 1], first_only=changes[1, 0],
                             second_only=changes[0, 1], neither=changes[0, 0]),
                identical_swapped=sum(a["reply"] == b["reply"] for a, b in
                                      zip(select("quantity"), select("advance"), strict=True)))


def tabulate(packet, mapping, scores, arms):
    ids = {r["id"] for r in packet}
    expected = {(n, arm) for n in range(1, 37) for arm in arms}
    if (len(ids) != len(packet) or ids != mapping.keys() or ids != scores.keys()
            or len(ids) != len(expected) or set(mapping.values()) != expected):
        raise ValueError("expected one judgment per case and prompt")
    grouped, seen = defaultdict(dict), {}
    for item in packet:
        code = item["id"]
        n, arm = mapping[code]
        coord = coordinates(n)
        row = scores[code]
        passed = assess(item["reply"], row, coord[-1])
        judgment = tuple(row[k] for k in ("focus", *FLAGS))
        identity = (item["problem"], item["attempt"], item["reply"])
        if judgment != seen.setdefault(identity, judgment):
            raise ValueError("inconsistent anonymous duplicates")
        grouped[arm][coord] = dict(row, passed=passed, reply=item["reply"])
    return {name: aggregate(group) for name, group in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    packet, mapping, texts, totals, raw_digest = verified()
    if not args.score:
        save(PACKET, packet)
        print("Anonymous replies", len(packet), checksum(PACKET))
        return
    ratings = json.loads(RATINGS.read_bytes())
    if PACKET.read_bytes() != encode(packet) or ratings["packet_sha256"] != checksum(PACKET):
        raise ValueError("different rating packet")
    metrics = tabulate(packet, mapping, ratings["scores"], texts)
    result = dict(review="exploratory AI", metrics=metrics, run=totals, responses_sha256=raw_digest,
                  packet_sha256=checksum(PACKET), ratings_sha256=checksum(RATINGS),
                  audit_sha256=checksum(AUDIT))
    save(OUT / "ai-summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
