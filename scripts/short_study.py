"""Offline short-reply follow-up. No access to reference answers."""

import json
import re
import tomllib
from collections import defaultdict

from scripts.data_store import load_development
from scripts.fetch_qwen import ROOT, checksum
from scripts.length_check import REQUEST
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT, prompts, protocol, sample, user_message
from scripts.run_prompt_pilot import BASE, POLICY, run

CONFIG = ROOT / "configs/short_study.toml"
PLAN = tomllib.loads(CONFIG.read_text())
OUT = BASE / "short"
AUDIT = OUT / "input-audit.json"
RUN = OUT / "run"


def versions():
    texts = prompts()
    for name in PLAN["additional_prompts"]:
        if not re.fullmatch("[a-z]+", name) or name in texts:
            raise ValueError("invalid candidate name")
        value = (ROOT / "prompts" / f"{name}.txt").read_bytes().decode()
        if not value.strip() or "<|" in value or value in texts.values():
            raise ValueError("invalid additional prompt")
        texts[name] = value
    if len(texts) > 7:
        raise ValueError("prompt search budget exceeded")
    return texts


def fresh(rows):
    """Continue the original ordering past *all* prior screened groups."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    seed = PILOT["seed"]
    first, last = PLAN["first"], PLAN["last"]
    previous = {r["group_id"] for _, r in sample(rows)}
    if not len(previous) < first <= last <= len(groups):
        raise ValueError("invalid practice group range")
    order = sorted(groups, key=lambda g: (key(seed, "prompt-pilot", g), g))
    chosen = order[first - 1:last]
    if previous.intersection(chosen):
        raise ValueError("overlap with the pilot")
    return [(i, min(groups[g], key=lambda r: (key(seed, "dialogue", r["record_id"]),
                                              r["record_id"])))
            for i, g in enumerate(chosen, first)]


def eligible(screened):
    excluded = set(PLAN["ambiguous"])
    if not excluded.issubset(i for i, _ in screened):
        raise ValueError("exclusions outside sample")
    seeds = POLICY["generation_seeds"]
    kept = [(i, row) for i, row in screened if i not in excluded]
    return [(i, row, seeds[j % len(seeds)]) for j, (i, row) in enumerate(kept)]


def render_ids(tokenizer, row, system):
    user = user_message(row) + "\n" + REQUEST
    messages = [{"role": "user", "content": user}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                        add_generation_prompt=True, enable_thinking=False)
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    expected += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if list(ids) != tokenizer.encode(expected, add_special_tokens=False):
        raise ValueError("unexpected role, thinking or token template")
    if len(ids) + POLICY["max_tokens"] > PILOT["context_limit"]:
        raise ValueError("context budget exceeded")
    return list(ids)


def fingerprint(planned):
    return {
        "original": protocol(), "request": REQUEST, "config": checksum(CONFIG),
        "short_study": checksum(ROOT / "scripts/short_study.py"),
        "prompts": {k: digest(v.encode()) if v else None for k, v in versions().items()},
        "cases": key([(n, row["record_id"], seed) for n, row, seed in planned]),
    }


def planned_cases(audit):
    planned = eligible(fresh(load_development("prompt")))
    if fingerprint(planned) != audit["protocol"]:
        raise ValueError("short study differs from the input audit")
    return planned


def main():
    audit = json.loads(AUDIT.read_bytes())
    run(RUN, AUDIT, audit, planned_cases(audit), versions(), render_ids, show_results=False)


if __name__ == "__main__":
    main()
