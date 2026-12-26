"""Replay the post hoc error audit from local trial records. No split or model loads."""

import json
import operator
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts import score_adapter_comparison as trial
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.score_review import SCALES, agreement, success

OUT = trial.OUT.parent / "approval-v1"
ORIGINAL = "3ea2fa90390580d85686cab9ae418865e476e4db14aafee2b5743a732f3fa224"
SECOND = "9dd7651309c8cbc2860f43d84b2318a4d67ea242612129b329e43676f63870cf"
ERRORS = ("quantity", "relation", "compute", "target", "unclear")
CATEGORIES = ("result", "step", "premise", "vague", "valid", "none")
EXPLICIT = {"result", "step"}
INCLUSIVE = EXPLICIT | {"premise", "vague"}


def pinned(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"changed evidence in {path.name}")
    return raw


def calculate(expression):
    """Evaluate manually transcribed postfix calculations with exact decimal inputs."""
    operations = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    stack = []
    for word in expression.split():
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", word):
            stack.append(Fraction(word))
        elif word in operations and len(stack) >= 2:
            right = stack.pop()
            if word == "/" and right == 0:
                raise ValueError("zero divisor")
            stack.append(operations[word](stack.pop(), right))
        else:
            raise ValueError("invalid operation or operand")
    if len(stack) != 1:
        raise ValueError("incomplete calculation")
    return stack[0]


def check_answer(item, work, span):
    # The reviewer selected a verbatim answer span from each archived note.
    # Check its first number, including number words found in these notes.
    if not span.strip() or span not in item["solution"]:
        raise ValueError("missing answer span")
    number = re.search(r"\b(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|three|four|eight)\b", span)
    if not number:
        raise ValueError("no number in span")
    token = number.group().replace(",", "")
    value = {"three": "3", "four": "4", "eight": "8"}.get(token, token)
    if (work["error"] not in ERRORS or not work["reason"].strip()
            or type(work["answer"]) is not int or type(work["submitted"]) is not int
            or str(work["submitted"]) != item["attempt"].strip().splitlines()[-1].strip()
            or work["submitted"] == work["answer"] or calculate(work["formula"]) != work["answer"]
            or Fraction(value) != work["answer"]):
        raise ValueError("reconcile student work, calculation and solution note")


def grade(row):
    cat = row["category"]
    if (set(row) != {*SCALES, "category", "reason", "check", "mixed", "borderline"}
            or cat not in CATEGORIES or not row["reason"].strip()
            or any(type(row[k]) is not int or row[k] not in (0, 1)
                   for k in ("check", "mixed", "borderline"))
            or (cat in EXPLICIT and row["math"] != 0)
            or (row["mixed"] and cat not in EXPLICIT)):
        raise ValueError("inconsistent second reading")
    return dict(row, success=success(row), approval=int(cat in EXPLICIT),
                inclusive=int(cat in INCLUSIVE))


def opening_match(text):
    """Post hoc language check only. Neither grading pass uses this to assign labels."""
    first = re.split(r"(?<=[.?!])\s+", text, maxsplit=1)[0]
    return bool(re.search(r"\bcorrect(?:ly)?\b", first, re.IGNORECASE))


def match(packet, responses, salt):
    lookup = {r["id"]: r for r in packet}
    if not packet or len(lookup) != len(packet) or len(packet) != len(responses):
        raise ValueError("duplicate or missing reply")
    mapping, cases, inputs = {}, {}, {}
    for r in responses:
        n, arm = r["case"], r["condition"]
        code = key(salt, "blind", n, arm)[:16]
        if code not in lookup or code in mapping or arm not in ("B", "C"):
            raise ValueError("unmatched condition")
        item = lookup[code]
        work = key("work", item["problem"], item["attempt"])
        context = (work, item["solution"], r["input_digest"], r["seed"])
        if (r["finish"] != "stop" or not r["text"].strip() or item["reply"] != r["text"]
                or context != cases.setdefault(n, context) or inputs.setdefault(work, n) != n):
            raise ValueError("unpaired attempts, inputs, seeds or replies")
        mapping[code] = (n, arm)
    if len(mapping) != 2 * len(cases):
        raise ValueError("missing comparison arm")
    return mapping


def collect(packet, mapping, old, work, spans, ratings):
    distinct, arms = {}, {"B": {}, "C": {}}
    seen = set()
    for item in packet:
        code = item["id"]
        n, arm = mapping[code]
        w = key("work", item["problem"], item["attempt"])
        j = key("response", w, item["reply"])
        if w not in work or w not in spans or j not in ratings:
            raise ValueError("missing audit decision")
        check_answer(item, work[w], spans[w])
        seen.add(w)
        first = {k: old[code][k] for k in (*SCALES, "approval")}
        first["success"] = success(first)
        second = grade(ratings[j])
        pair = (first, second)
        if pair != distinct.setdefault(j, pair) or n in arms[arm]:
            raise ValueError("different grades on identical text or duplicate case")
        arms[arm][n] = dict(second, error=work[w]["error"], original=first,
                            changed=first["success"] != second["success"],
                            opening=opening_match(item["reply"]))
    if (set(ratings) != set(distinct) or seen != set(work) or seen != set(spans)
            or arms["B"].keys() != arms["C"].keys() or len(seen) != len(arms["B"])):
        raise ValueError("incomplete audit or extra decisions")
    return distinct, arms


def repeat(distinct):
    scores = {}
    for field in (*SCALES, "success", "approval"):
        left, right = zip(*[(a[field], b[field]) for a, b in distinct.values()])
        scores[field] = dict(agreement(left, right), same=sum(a == b for a, b in zip(left, right)),
                             lower=sum(a > b for a, b in zip(left, right)),
                             higher=sum(a < b for a, b in zip(left, right)))
    return scores


def totals(rows):
    def breakdown(group):
        return dict(n=len(group), explicit=sum(r["approval"] for r in group),
                    checked=sum(r["check"] for r in group),
                    approved_without_check=sum(r["approval"] and not r["check"] for r in group))

    return dict(**breakdown(rows),
                by_error={e: breakdown([r for r in rows if r["error"] == e]) for e in ERRORS},
                scope=dict(Counter(r["category"] for r in rows)),
                original_approval=sum(r["original"]["approval"] for r in rows),
                mixed=sum(r["mixed"] for r in rows), inclusive=sum(r["inclusive"] for r in rows),
                clear_only=sum(r["approval"] and not r["borderline"] for r in rows),
                opening=dict(Counter(r["category"] for r in rows if r["opening"])),
                missed_by_opening=sum(r["approval"] and not r["opening"] for r in rows),
                first_pass=sum(r["original"]["success"] for r in rows),
                second_pass=sum(r["success"] for r in rows),
                lost=sum(r["original"]["success"] and not r["success"] for r in rows),
                gained=sum(r["success"] and not r["original"]["success"] for r in rows))


def paired(arms, field):
    pairs = Counter((b[field], arms["C"][n][field]) for n, b in arms["B"].items())
    return dict(both=pairs[1, 1], only_B=pairs[1, 0], only_C=pairs[0, 1], neither=pairs[0, 0])


def replay():
    # The two summary digests bind both chains of private evidence.
    previous = json.loads(pinned(trial.OUT / "ai-summary.json", ORIGINAL))
    raw = pinned(trial.OUT / "responses.jsonl", previous["responses_sha256"])
    packet = json.loads(pinned(trial.PACKET, previous["packet_sha256"]))
    first = json.loads(pinned(trial.RATINGS, previous["ratings_sha256"]))
    second = json.loads(pinned(OUT / "second.json", SECOND))
    spans = json.loads(pinned(OUT / "solution-spans.json", second["spans"]))
    work = json.loads(pinned(OUT / "work.json", spans["work"]))
    pinned(ROOT / "docs/APPROVAL_PLAN.md", work["plan"])
    pinned(ROOT / "docs/REVIEW.md", second["review"])
    pinned(ROOT / "evaluation/README.md", second["rubric"])
    if work["packet"] != previous["packet_sha256"] or first["packet_sha256"] != work["packet"]:
        raise ValueError("different packet")
    rows = [json.loads(line) for line in raw.splitlines()]
    mapping = match(packet, rows, digest(raw))
    rebuilt = trial.tabulate(packet, mapping, rows, first["scores"])
    if any(v != previous[k] for k, v in rebuilt.items()):
        raise ValueError("archived scores did not reproduce")
    distinct, arms = collect(packet, mapping, first["scores"], work["work"], spans["spans"],
                             second["ratings"])
    fields = ("approval", "inclusive", "check", "success", "changed")
    return dict(original=ORIGINAL, second=SECOND, plan=work["plan"], script=checksum(Path(__file__)),
                problems=len(work["work"]), distinct=len(distinct), repeat=repeat(distinct),
                conditions={arm: totals(list(data.values())) for arm, data in arms.items()},
                paired={field: paired(arms, field) for field in fields})


if __name__ == "__main__":
    os.umask(0o077)
    report = replay()
    save(OUT / "summary.json", report)
    print(json.dumps(report, indent=2))
    print("Audit SHA-256", checksum(OUT / "summary.json"))
