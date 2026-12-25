"""Prepare or run tightly matched synthetic mistakes with unchanged final claims."""

import argparse
import json
import os
import re

from scripts import step_check
from scripts.audit_targets import setup
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import BASE, POLICY, run
from scripts.short_study import AUDIT as SHORT, REQUEST, render_ids

OUT = BASE / "reasoning-pairs-v1"
AUDIT = OUT / "input-audit.json"
RUN = OUT / "run"
SOURCES = (
    "scripts/reasoning_pairs.py", "docs/REASONING_PAIRS.md", "scripts/prompt_inputs.py",
    "scripts/short_study.py", "scripts/run_prompt_pilot.py", "scripts/step_check.py",
    "scripts/audit_targets.py", "configs/study.toml", "configs/prompt_pilot.toml",
    "configs/qwen.lock.json", "uv.lock",
)


def problems():
    """Family, question, work template, original and copied numbers, true and claimed results."""
    for a, b in ((42, 17), (73, 26), (83, 47)):
        ones = a % 10 + 10 - b % 10
        tens = a // 10 - b // 10
        work = (f"I wrote down {{start}} - {b}. I traded one ten for ten ones. "
                f"For the ones I got {a % 10 + 10} - {b % 10} = {ones}. "
                f"For the tens I used {a // 10} - {b // 10} = {tens}.")
        if not 0 < ones < 10 or 10 * tens + ones != (a + 10) - b:
            raise ValueError("invalid borrowing example")
        yield "subtract", f"What is {a} - {b}?", work, a, a + 10, a - b, 10 * tens + ones

    for a, b in ((38, 27), (56, 18), (47, 36)):
        ones = a % 10 + b % 10
        tens = a // 10 + b // 10
        work = (f"I wrote down {{start}} + {b}. I added the ones and got "
                f"{a % 10} + {b % 10} = {ones}. I wrote {ones % 10} in the ones place. "
                f"I put {tens} in the tens place.")
        if not 10 <= ones < 20 or 10 * tens + ones % 10 != (a - 10) + b:
            raise ValueError("invalid carrying example")
        yield "add", f"What is {a} + {b}?", work, a, a - 10, a + b, 10 * tens + ones % 10

    for count, duration, elapsed in ((6, 2, 8), (4, 3, 9), (7, 4, 12)):
        question = (f"A machine makes {count} labels every {duration} minutes at a steady rate. "
                    f"How many labels does it make in {elapsed} minutes?")
        work = (f"I wrote down {count} labels per {{start}}-minute interval. "
                f"I counted {elapsed} intervals in {elapsed} minutes. "
                f"I multiplied {elapsed} by {count}.")
        if elapsed % duration:
            raise ValueError("expected whole intervals")
        yield "rate", question, work, duration, 1, elapsed // duration * count, elapsed * count

    for top, bottom, total in ((3, 5, 40), (2, 7, 42), (3, 4, 36)):
        size, remainder = divmod(total, bottom)
        question = f"Of {total} tiles, {top}/{bottom} are blue. How many tiles are blue?"
        work = (f"I wrote down {{start}}/{bottom} of {total}. I split the tiles into "
                f"{bottom} equal groups of {size} tiles. I counted one group for the blue tiles.")
        if remainder or not 1 < top < bottom:
            raise ValueError("invalid fraction example")
        yield "fraction", question, work, top, 1, top * size, size


def planned():
    rows = []
    for i, (_, question, template, given, copied, answer, claim) in enumerate(problems()):
        works = [template.format(start=x) + f" My answer is {claim}." for x in (given, copied)]
        if answer == claim or sum(a != b for a, b in zip(*works, strict=True)) != 1:
            raise ValueError("need one changed digit and a shared wrong claim")
        for work in works:
            if str(answer) in re.findall(r"\d+", question + " " + work):
                raise ValueError("unexpected solution numeral in input")
            row = {"question": question, "student_work": work}
            row["record_id"] = key("reasoning", row)
            rows.append((len(rows) + 1, row, POLICY["generation_seeds"][i % 3]))
    if len(rows) != 24 or len({row["question"] for _, row, _ in rows}) != 12:
        raise ValueError("expected twelve problem pairs")
    return rows


def design():
    plan = planned()
    order = sorted(plan, key=lambda r: key(PILOT["seed"], "reasoning-order", r[0]))
    texts = {"plain": None, **step_check.conditions()}
    hashes = {name: digest(text.encode()) if text else None for name, text in texts.items()}
    previous = BASE / "arithmetic-pairs-v1/input-audit.json"
    if (checksum(previous) != "18ea6013913df0f0ce05b4782378ada831e1edb08d59cf5ef560ebd43465dda9"
            or hashes != json.loads(previous.read_bytes())["protocol"]["prompts"]):
        raise ValueError("different prompt versions")
    policy = {"synthetic_only": True, "request": REQUEST, "prompts": hashes,
              "order_seed": PILOT["seed"], "seeds": POLICY["generation_seeds"],
              "cases": key(plan), "order": key(order),
              "sources": {p: checksum(ROOT / p) for p in SOURCES}}
    return policy, order, texts


def preview(tokenizer, texts):
    plan = planned()
    hashes, lengths = [], []
    for (_, left, seed), (_, right, other) in zip(plan[::2], plan[1::2], strict=True):
        if seed != other or left["question"] != right["question"]:
            raise ValueError("unmatched problem or seed")
        for text in texts.values():
            a, b = (render_ids(tokenizer, r, text) for r in (left, right))
            if sum(x != y for x, y in zip(a, b, strict=True)) != 1:
                raise ValueError("expected a single token change")
            hashes.extend((key(a), key(b)))
            lengths.append(len(a))
    if len(set(hashes)) != 96:
        raise ValueError("expected 96 unique inputs")
    return {"inputs_sha256": key(hashes), "tokens": [min(lengths), max(lengths)],
            "matched_calls": len(lengths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.generate and RUN.exists():
        raise FileExistsError("preserving existing run")
    protocol, order, texts = design()
    prior = json.loads(SHORT.read_bytes())
    tokenizer, _ = setup()
    audit = {"protocol": protocol, "tokenizer": prior["tokenizer"],
             "template_digest": prior["template_digest"], "preview": preview(tokenizer, texts)}
    OUT.mkdir(exist_ok=True)
    save(AUDIT, audit)
    print(audit["preview"], "Audit SHA-256", checksum(AUDIT), flush=True)
    if args.generate:
        run(RUN, AUDIT, audit, order, texts, render_ids, show_results=False)


if __name__ == "__main__":
    main()
