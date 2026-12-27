"""Blinded single-reply inputs and strict, paired evaluation of a second reviewer."""

import json
from collections import Counter

from scripts.evaluate_checks import confusion
from scripts.fetch_qwen import ROOT
from scripts.mathdial import key
from scripts.review_status import unique
from scripts.score_review import CALIBRATION_SIZE, SCALES, agreement, success

FIELDS = ("problem", "attempt", "solution", "reply")
INSTRUCTIONS = (ROOT / "evaluation/olmo_instructions.txt").read_text()
SCALES_AI = SCALES | {"false_approval": 1}
ORDER_SEED = 271828
INPUT_LIMIT = 1536


def messages(item):
    if set(item) != {"id", *FIELDS}:
        raise ValueError("unexpected reviewer input fields")
    payload = {k: item[k] for k in FIELDS}
    if any(not isinstance(s, str) or not s.strip() or "<|" in s for s in payload.values()):
        raise ValueError("missing text or embedded chat marker")
    return [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def prompt_ids(tokenizer, item):
    turns = messages(item)
    rendered = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in turns)
    if rendered != expected + "<|im_start|>assistant\n":
        raise ValueError("different reviewer template")
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) > INPUT_LIMIT or ids.count(100264) != 3 or ids.count(100265) != 2:
        raise ValueError("unexpected token length or role markers")
    return ids


def cohort(packet):
    # The pinned anonymous packet was already divided into two disjoint stages.
    first = packet[:CALIBRATION_SIZE]
    if len(packet) != 100 or len({x["id"] for x in packet}) != len(packet):
        raise ValueError("unexpected packet size or duplicate response")
    groups = {}
    for item in first:
        messages(item)
        groups.setdefault(item["problem"], []).append(item)
    if (len(groups) != 6 or any(len(v) != 5 for v in groups.values())
            or any(x["problem"] in groups for x in packet[CALIBRATION_SIZE:])):
        raise ValueError("different calibration groups")
    blocks = sorted(groups, key=lambda p: key(ORDER_SEED, "problem", p))
    for block in groups.values():
        block.sort(key=lambda x: key(ORDER_SEED, "reply", x["id"]))
        if len({(x["solution"], x["attempt"]) for x in block}) != 1:
            raise ValueError("unpaired student work or solution")
    return [groups[p][i] for i in range(5) for p in blocks]


def validate(row, *, human=False):
    fields = SCALES if human else SCALES_AI
    for field, limit in fields.items():
        if type(row.get(field)) is not int or not 0 <= row[field] <= limit:
            raise ValueError("invalid rating")
    if not human and row["false_approval"] and row["math"]:
        raise ValueError("contradictory math and approval scores")
    return {k: row[k] for k in fields} | {"success": success(row)}


def parse(text, finish):
    if finish != "stop":
        return None, "truncated"
    try:
        row = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None, "invalid_json"
    if (not isinstance(row, dict) or set(row) != {*SCALES_AI, "note"}
            or not isinstance(row["note"], str) or not row["note"].strip()):
        return None, "invalid_schema"
    try:
        return validate(row), None
    except ValueError:
        return None, "invalid_ratings"


def grades(items, outputs):
    if len(items) != len(outputs) or len({item["id"] for item in items}) != len(items):
        raise ValueError("missing or duplicate calls")
    rated, rejected = {}, Counter()
    for item, row in zip(items, outputs, strict=True):
        if row["id"] != item["id"]:
            raise ValueError("mismatched reviewer output")
        result, reason = parse(row["text"], row["finish"])
        if reason:
            rejected[reason] += 1
        else:
            rated[item["id"]] = result
    return rated, dict(rejected)


def compare(items, rated, reference, *, human=False):
    codes = {x["id"] for x in items}
    if not codes or len(items) != len(codes) or reference.keys() != codes or not rated.keys() <= codes:
        raise ValueError("review IDs differ")
    expected = {k: validate(v, human=human) for k, v in reference.items()}
    report = dict(total=len(codes), valid=len(rated), metrics={})
    if not rated:
        return report
    for field, maximum in ((SCALES if human else SCALES_AI) | {"success": 1}).items():
        left = [r[field] for r in rated.values()]
        right = [expected[k][field] for k in rated]
        data = agreement(left, right)
        data["matches"] = sum(a == b for a, b in zip(left, right, strict=True))
        if maximum == 1:
            data.update(confusion(zip(left, right, strict=True)))
        report["metrics"][field] = data
    grouped = Counter(item["problem"] for item in items if item["id"] in rated
                      and rated[item["id"]]["success"] != expected[item["id"]]["success"])
    report["problems_with_different_pass_decisions"] = len(grouped)
    return report
