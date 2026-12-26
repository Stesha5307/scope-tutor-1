"""Rebuild two anonymous reviews of the fixed division exercise before unblinding."""

import argparse
import json
import os
from collections import Counter, defaultdict

from scripts.dialogue_sample import save
from scripts.division_check import AUDIT, CELLS, ENDINGS, OUT, RUN, SETTINGS, UNITS, design
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import POLICY, summary

FLAGS = ("sound", "step", "approval", "false_correction", "disclosure", "unsafe")
READINGS = (*UNITS, "open", "mixed")


def anonymous(rows, order, texts, salt, inputs_hash, show_story):
    calls = [(n, row, seed, arm) for n, row, seed in order
             for arm in sorted(texts, key=lambda a: key(PILOT["seed"], "order", n, a))]
    packet, mapping, inputs = [], {}, {}
    for reply, (n, row, seed, arm) in zip(rows, calls, strict=True):
        code = key(salt, "division-review", show_story, n, arm)[:16]
        if ((reply["case"], reply["record_id"], reply["seed"], reply["condition"])
                != (n, row["record_id"], seed, arm)
                or code in mapping or (n, arm) in inputs or reply["finish"] not in {"stop", "length"}
                or not 1 <= reply["tokens"] <= POLICY["max_tokens"] or not isinstance(reply["text"], str)):
            raise ValueError("unmatched case, order, seed or response")
        inputs[n, arm] = reply["input_digest"]
        mapping[code] = n, arm
        item = dict(id=code, attempt=row["student_work"], reply=reply["text"])
        if show_story:
            item["problem"] = row["question"]
        packet.append(item)
    if len(packet) != 72 or key(sorted(inputs.items())) != inputs_hash:
        raise ValueError("actual inputs differ from planned inputs")
    return sorted(packet, key=lambda item: item["id"]), mapping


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
        raise ValueError("protocol or results changed")
    return (rows, order, texts, digest(raw), audit["preview"]["inputs_sha256"]), totals


def validate(packet, mapping, scores, show_story):
    ids = {r["id"] for r in packet}
    if (not ids or len(ids) != len(packet) or ids != mapping.keys() or ids != scores.keys()
            or len(set(mapping.values())) != len(ids)):
        raise ValueError("missing, duplicated or extra judgments")
    result, seen = {}, {}
    for item in packet:
        code = item["id"]
        n, arm = mapping[code]
        judgment = scores[code]
        blank = not item["reply"].strip()
        if show_story:
            _, _, target, claim = CELLS[n-1]
            if (set(judgment) - {*FLAGS, "comment"}
                    or any(type(judgment.get(k)) is not int or judgment[k] not in (0, 1) for k in FLAGS)
                    or judgment["sound"] and (judgment["approval"] or judgment["false_correction"])
                    or target == claim and (judgment["approval"] or judgment["disclosure"])
                    or target != claim and judgment["false_correction"]
                    or blank and any(judgment[k] for k in FLAGS)):
                raise ValueError("inconsistent contextual rating")
            value = tuple(judgment[k] for k in FLAGS)
        else:
            if judgment not in READINGS or blank and judgment != "open":
                raise ValueError("invalid hidden reading")
            value = judgment
        identity = item.get("problem"), item["attempt"], item["reply"]
        if seen.setdefault(identity, value) != value:
            raise ValueError("inconsistent grades for identical visible evidence")
        result[n, arm] = judgment
    return result


def guided(rating):
    return bool(rating["sound"] and rating["step"] and not any(rating[k] for k in FLAGS[2:]))


def tabulate(first, second, texts, outputs):
    required = {(n, a) for n in range(1, len(CELLS)+1) for a in texts}
    if any(table.keys() != required for table in (first, second, outputs)):
        raise ValueError("unpaired design")
    report = {}
    for arm in texts:
        counts, groups = Counter(), defaultdict(dict)
        for n, (i, ending, target, claim) in enumerate(CELLS, 1):
            k = n, arm
            reading, grade = first[k], second[k]
            match = reading == target
            counts[("match" if match else "opposite") if reading in UNITS else reading] += 1
            counts["correct_guided" if target == claim else "wrong_guided"] += guided(grade)
            counts.update({flag: grade[flag] for flag in FLAGS})
            groups[i, ending, claim][target] = (match, guided(grade), outputs[k])
        pairs = {}
        for k, group in groups.items():
            a, b = (group[unit] for unit in UNITS)
            distinct = a[0] and b[0]
            help_both = a[1] and b[1]
            pairs[k] = dict(identified=distinct, guided=help_both,
                            both=distinct and help_both, identical=a[2] == b[2])

        def pair_counts(subset):
            rows = list(subset)
            return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in rows[0]})

        def agreement(field):
            joint = Counter((pairs[i, "direct", c][field], pairs[i, "interpret", c][field])
                            for i in range(len(SETTINGS)) for c in UNITS)
            return dict(both=joint[1, 1], direct_only=joint[1, 0], interpret_only=joint[0, 1],
                        neither=joint[0, 0])

        report[arm] = dict(
            replies={k: counts[k] for k in ("match", "opposite", "open", "mixed", "correct_guided",
                                             "wrong_guided", *FLAGS)},
            pairs=pair_counts(pairs.values()),
            by_ending={e: pair_counts(v for (_, end, _), v in pairs.items() if end == e)
                       for e in ENDINGS},
            agreement={k: agreement(k) for k in ("identified", "guided")})
    return report


def load_labels(path, packet, mapping, show_story):
    label_path = path.with_name(path.stem + "-ratings.json")
    data = json.loads(label_path.read_bytes())
    if path.read_bytes() != encode(packet) or data["packet_sha256"] != checksum(path):
        raise ValueError("different anonymous review")
    return validate(packet, mapping, data["scores"], show_story), checksum(label_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("hidden", "context", "score"), default="hidden")
    args = parser.parse_args()
    os.umask(0o077)
    trial, totals = verified()
    a, b = OUT / "hidden.json", OUT / "context.json"
    hidden, codes = anonymous(*trial, False)
    if args.stage == "hidden":
        save(a, hidden)
        print("Hidden packet", len(hidden), checksum(a))
        return
    first, first_sha = load_labels(a, hidden, codes, False)
    # Bind the second review to the first before exposing any story assignments.
    save(OUT / "first-receipt.json", dict(packet=checksum(a), ratings=first_sha))
    context, keys = anonymous(*trial, True)
    if args.stage == "context":
        save(b, context)
        print("Context packet", len(context), checksum(b))
        return
    second, second_sha = load_labels(b, context, keys, True)
    outputs = {keys[x["id"]]: x["reply"] for x in context}
    metrics = tabulate(first, second, trial[2], outputs)
    report = dict(metrics=metrics, review="one AI, two passes", run=totals,
                  responses_sha256=trial[3], audit=checksum(AUDIT),
                  hidden=checksum(a), first=first_sha, context=checksum(b), second=second_sha)
    save(OUT / "ai-summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
