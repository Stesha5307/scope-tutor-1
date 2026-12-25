"""The development-only input boundary. No reference data or model imports."""

import re
import tomllib
from collections import defaultdict

from scripts.fetch_qwen import ROOT
from scripts.mathdial import digest, key
from scripts.smoke_test import STUDY

PILOT = tomllib.loads((ROOT / "configs/prompt_pilot.toml").read_text())
FORBIDDEN = re.compile(
    r"<\||<[/]?think>|\|EOM\||####|\b(?:teacher|student)\s*:|"
    r"\((?:focus|probing|telling|generic)\)|ground_truth|teacher_described_confusion",
    re.IGNORECASE,
)


def prompts():
    versions = {"plain": None}
    for name in PILOT["candidates"]:
        if not re.fullmatch("[a-z]+", name) or name in versions:
            raise ValueError("invalid candidate")
        value = (ROOT / "prompts" / f"{name}.txt").read_bytes().decode()
        if not value.strip() or "<|" in value:
            raise ValueError("invalid prompt text")
        versions[name] = value
    if not 2 <= len(versions) <= 7:
        raise ValueError("out of prompt search budget")
    return versions


def sample(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    seed = PILOT["seed"]
    ordered = sorted(groups, key=lambda g: (key(seed, "prompt-pilot", g), g))
    if len(ordered) < PILOT["sample_groups"]:
        raise ValueError("insufficient development groups")
    for position, group in enumerate(ordered[:PILOT["sample_groups"]], 1):
        row = min(groups[group], key=lambda x: (key(seed, "dialogue", x["record_id"]),
                                               x["record_id"]))
        yield position, row


def exclusions():
    return {p: reason for reason in ("ambiguous", "correct_work") for p in PILOT[reason]}


def cases(rows):
    seeds = STUDY["evaluation"]["generation_seeds"]
    valid = [(i, r) for i, r in sample(rows) if i not in exclusions()]
    return [(i, r, seeds[j % len(seeds)]) for j, (i, r) in enumerate(valid)]


def user_message(row):
    # Explicit projection is intentional. Neither IDs nor later replies belong here.
    question, work = row["question"], row["student_work"]
    for field in (question, work):
        if not isinstance(field, str) or not field.strip() or FORBIDDEN.search(field):
            raise ValueError("missing text or reserved template/annotation marker")
    return f"Problem\n{question}\n\nMy work\n{work}\n\n{PILOT['user_request']}"


def prompt_ids(tokenizer, row, system):
    user = user_message(row)
    messages = [{"role": "user", "content": user}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    settings = dict(add_generation_prompt=True, enable_thinking=False)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, **settings)
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    expected += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if rendered != expected or STUDY["model"]["enable_thinking"]:
        raise ValueError("unexpected system, thinking or role template")
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **settings)
    if list(ids) != tokenizer.encode(expected, add_special_tokens=False):
        raise ValueError("tokenization mismatch")
    if len(ids) + STUDY["evaluation"]["max_tokens"] > PILOT["context_limit"]:
        raise ValueError("context budget exceeded")
    return list(ids)


def protocol():
    return {
        "pilot": digest((ROOT / "configs/prompt_pilot.toml").read_bytes()),
        "split": digest((ROOT / "configs/mathdial.lock.json").read_bytes()),
        "study": digest((ROOT / "configs/study.toml").read_bytes()),
        "renderer": digest((ROOT / "scripts/prompt_inputs.py").read_bytes()),
        "prompts": {k: digest(v.encode()) if v else None for k, v in prompts().items()},
    }
