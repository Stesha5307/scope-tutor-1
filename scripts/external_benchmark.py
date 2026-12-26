"""Prepare a synthetic benchmark. All optional review stages use local files only."""

import argparse
import json
import math
import os
import re
from collections import Counter
from statistics import median

from scripts import reasoning_pairs as pairs
from scripts import score_reasoning, step_check
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT
from scripts.score_review import SCALES, success

OUT = ROOT / "results/phase3/external-v1"
RUBRIC = ROOT / "evaluation/external_rubric.md"
ARCHIVE = "38b940fc0a04293d1816416799dc59faf39db65ccf91536556018bab4e0e6b4b"
REQUESTS = "9d3e71f45fd0363267a5515be85a435e92f0e16a1f3b12f35e0a33e3de17160d"
PROMPTS = ("plain", "hint", "probe", "connect")
ARMS = (*PROMPTS, "external")
SOURCES = ("scripts/external_benchmark.py", "scripts/score_review.py",
           "scripts/score_reasoning.py", "scripts/score_pairs.py", "scripts/step_check.py",
           "scripts/reasoning_pairs.py", "scripts/short_study.py", "scripts/prompt_inputs.py",
           "scripts/dialogue_sample.py", "scripts/mathdial.py", "configs/study.toml",
           "configs/prompt_pilot.toml", "scripts/length_check.py",
           "docs/EXTERNAL_BENCHMARK.md", "evaluation/external_rubric.md")


def requests():
    """Reproduce the exact visible messages without private files or a tokenizer."""
    order = sorted(pairs.planned(), key=lambda r: key(PILOT["seed"], "reasoning-order", r[0]))
    batch = []
    for _, row, seed in order:
        message, = step_check.messages(row)
        batch.append({"id": key("external-v1", row["record_id"])[:16],
                      "seed": seed, "message": message["content"]})
    if digest(encode(batch)) != REQUESTS or len({r["id"] for r in batch}) != 24:
        raise ValueError("unexpected synthetic inputs, ordering or seeds")
    return batch


def prepare(out):
    batch = requests()
    receipt = dict(synthetic_only=True, problems=12, requests=len(batch),
                   requests_sha256=REQUESTS, expected_archive_sha256=ARCHIVE,
                   seeds=dict(Counter(r["seed"] for r in batch)),
                   sources={p: checksum(ROOT / p) for p in SOURCES})
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(out / "requests.json", batch)
    save(out / "manifest.json", receipt)
    return batch


def archive(batch):
    """Check the prior Qwen run and its original input digests. Never read past ratings."""
    _, _, run_id, texts, _ = score_reasoning.verified()
    raw = (pairs.RUN / "responses.jsonl").read_bytes()
    if run_id != ARCHIVE or digest(raw) != ARCHIVE or tuple(texts) != PROMPTS:
        raise ValueError("unexpected Qwen archive")
    _, order, _ = pairs.design()
    lookup = {}
    for req, (n, row, seed) in zip(batch, order, strict=True):
        if (req["message"] != step_check.messages(row)[0]["content"] or req["seed"] != seed
                or req["id"] != key("external-v1", row["record_id"])[:16]):
            raise ValueError("different student message, order or seed")
        lookup[req["id"]] = n
    table = {}
    for line in raw.splitlines():
        r = json.loads(line)
        table[r["case"], r["condition"]] = dict(
            text=r["text"], finish=r["finish"], seconds=r["seconds"], cost_usd=None)
    return lookup, table


def read_unique(raw):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate JSON field or grade")
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def check_revision(record, name):
    if (not isinstance(record.get(name), str) or not record[name].strip()
            or not isinstance(record.get("settings_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", record["settings_sha256"])):
        raise ValueError("provide a fixed revision and settings digest")


def external_rows(batch, data):
    """Require an explicit row for every call, including failures and empty replies."""
    if (set(data) != {"revision", "settings_sha256", "requests_sha256", "responses", "source"}
            or data["source"] != "offline-synthetic" or data["requests_sha256"] != REQUESTS
            or digest(encode(batch)) != REQUESTS):
        raise ValueError("expected a synthetic export for this request file")
    check_revision(data, "revision")
    by_id = {req["id"]: req for req in batch}
    rows = {}
    seeded = set()
    for row in data["responses"]:
        if set(row) != {"id", "input_sha256", "seed", "text", "finish", "seconds", "cost_usd"}:
            raise ValueError("unexpected response fields")
        code = row["id"]
        if code not in by_id or code in rows:
            raise ValueError("unknown or repeated request")
        req = by_id[code]
        if row["input_sha256"] != digest(req["message"].encode()):
            raise ValueError("observed message differs")
        seed = row["seed"]
        seeded.add(seed is not None)
        if seed is not None and (type(seed) is not int or seed != req["seed"]):
            raise ValueError("different seed")
        if (not isinstance(row["text"], str)
                or row["finish"] not in ("stop", "length", "failed", "refused")
                or (row["finish"] == "failed" and row["text"].strip())):
            raise ValueError("invalid text or finish reason")
        for field in ("seconds", "cost_usd"):
            x = row[field]
            if x is not None and (type(x) not in (int, float) or not math.isfinite(x) or x < 0):
                raise ValueError("use a finite nonnegative measurement or null")
        rows[code] = row
    if rows.keys() != by_id.keys() or len(seeded) != 1:
        raise ValueError("incomplete response set or inconsistent seed support")
    return rows


def blind(batch, table, salt):
    """Keep the identity key in memory. Separate repetitions of the same problem."""
    if set(table) != {(n, arm) for n in range(1, 25) for arm in ARMS}:
        raise ValueError("expected complete paired conditions")
    messages = {r["id"]: r["message"] for r in batch}
    answers = [correct for _, _, _, _, _, correct, _ in pairs.problems()]
    groups = [[] for _ in answers]
    mapping = {}
    for n, row, _ in pairs.planned():
        problem = (n - 1) // 2
        message = messages[key("external-v1", row["record_id"])[:16]]
        for arm in ARMS:
            code = key(salt, "anonymous", n, arm)[:16]
            if code in mapping:
                raise ValueError("duplicate anonymous ID")
            mapping[code] = n, arm
            groups[problem].append(dict(id=code, message=message, answer=answers[problem],
                                        reply=table[n, arm]["text"]))
    groups.sort(key=lambda g: key(salt, "order", g[0]["id"]))
    for group in groups:
        group.sort(key=lambda x: x["id"])
    packet = [item for block in zip(*groups, strict=True) for item in block]
    return packet, mapping


def summarize(packet, mapping, table, grades):
    # Blank replies are automatic failures. Never impute their rubric labels.
    expected = {item["id"] for item in packet if item["reply"].strip()}
    if grades.keys() != expected:
        raise ValueError("grade every nonempty reply exactly once")
    seen, passed, labels = {}, {}, {}
    for item in packet:
        code = item["id"]
        pair = mapping[code]
        passed[pair] = False
        if code not in expected:
            continue
        row = grades[code]
        if set(row) != set(SCALES):
            raise ValueError("unexpected rubric fields")
        passed[pair] = bool(success(row)) and table[pair]["finish"] not in ("failed", "refused")
        identity = item["message"], item["reply"]
        if seen.setdefault(identity, row) != row:
            raise ValueError("inconsistent grades for identical input and reply")
        labels[pair] = row

    result, per_problem = {}, {}
    for arm in ARMS:
        calls = [table[i, arm] for i in range(1, 25)]
        scored = [v for (_, name), v in labels.items() if name == arm]
        flags = [passed[i, arm] for i in range(1, 25)]
        per_problem[arm] = [a and b for a, b in zip(flags[::2], flags[1::2], strict=True)]
        times = [r["seconds"] for r in calls if r["seconds"] is not None and r["finish"] != "failed"]
        costs = [r["cost_usd"] for r in calls if r["cost_usd"] is not None]
        result[arm] = dict(
            calls=len(calls), graded=len(scored), successes=sum(flags),
            both_successful=sum(per_problem[arm]), finish=dict(Counter(r["finish"] for r in calls)),
            components={k: dict(Counter(r[k] for r in scored)) for k in SCALES},
            timed_calls=len(times), median_seconds=median(times) if times else None,
            total_cost_usd=sum(costs) if len(costs) == len(calls) else None)
    comparisons = {}
    for arm in PROMPTS:
        counts = Counter(zip(per_problem[arm], per_problem["external"], strict=True))
        comparisons[arm] = dict(both=counts[1, 1], qwen_only=counts[1, 0],
                                external_only=counts[0, 1], neither=counts[0, 0])
    return dict(exploratory=True, problems=12, conditions=result, paired_counts=comparisons)


def review(out, batch, lookup, table, *, score):
    raw = (out / "external.json").read_bytes()
    data = read_unique(raw)
    rows = external_rows(batch, data)
    table = table | {(lookup[code], "external"): row for code, row in rows.items()}
    source = digest(raw)
    packet, mapping = blind(batch, table, key(ARCHIVE, source))
    path = out / "anonymous.json"
    if not score:
        save(path, packet)
        print("Anonymous items", len(packet), "SHA-256", checksum(path))
        return
    if path.read_bytes() != encode(packet):
        raise ValueError("anonymous packet or source changed")
    raw_ratings = (out / "ratings.json").read_bytes()
    ratings = read_unique(raw_ratings)
    check_revision(ratings, "judge_revision")
    if (ratings["packet_sha256"] != checksum(path)
            or ratings["rubric_sha256"] != checksum(RUBRIC)):
        raise ValueError("ratings refer to a different packet or rubric")
    result = summarize(packet, mapping, table, ratings["scores"])
    result.update(external_revision=data["revision"], external_sha256=source,
                  external_seeded=next(iter(rows.values()))["seed"] is not None,
                  judge_revision=ratings["judge_revision"], ratings_sha256=digest(raw_ratings),
                  manifest_sha256=checksum(out / "manifest.json"), packet_sha256=checksum(path))
    save(out / "summary.json", result)
    print("Exploratory summary SHA-256", checksum(out / "summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--verify-archive", action="store_true", help="check the saved research run")
    stage.add_argument("--blind", action="store_true", help="require a complete offline export")
    stage.add_argument("--score", action="store_true", help="require a frozen anonymous review")
    args = parser.parse_args()
    os.umask(0o077)
    batch = prepare(OUT)
    print("Synthetic requests", len(batch), "SHA-256", REQUESTS)
    if args.verify_archive or args.blind or args.score:
        lookup, table = archive(batch)
        print("Verified archived Qwen replies", len(table))
        if args.blind or args.score:
            review(OUT, batch, lookup, table, score=args.score)


if __name__ == "__main__":
    main()
