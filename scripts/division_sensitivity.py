"""Post hoc wording sensitivity. Replay the private ratings without changing them."""

import json
import os
import re
from collections import Counter
from pathlib import Path

from scripts.dialogue_sample import save
from scripts.division_check import CELLS, OUT, SETTINGS
from scripts.fetch_qwen import checksum
from scripts.score_division import anonymous, guided, load_labels, tabulate, verified

SUMMARY = "d5df6675d390884f450cafc5d61819d239e2853ddbc359a01a5901ef619fd0ce"


def bare_check(reply, setting):
    """A narrow test for a repeated question, without any item or container nouns."""
    total, divisor, item, unit, groups = setting
    words = set(re.findall("[a-z]+", reply.lower()))
    if words & {item, item.removesuffix("s"), unit, groups}:
        return False
    q = total // divisor
    return bool(re.search(rf"\bwhat does the (?:result|quotient) {q} represent "
                          r"in this (?:context|situation)\?$", reply.strip(), re.I))


def review():
    trial, _ = verified()
    if checksum(OUT / "ai-summary.json") != SUMMARY:
        raise ValueError("different original scores")
    original = json.loads((OUT / "ai-summary.json").read_bytes())
    hidden, ids = anonymous(*trial, False)
    visible, codes = anonymous(*trial, True)
    first, h = load_labels(OUT / "hidden.json", hidden, ids, False)
    second, c = load_labels(OUT / "context.json", visible, codes, True)
    outputs = {codes[r["id"]]: r["reply"] for r in visible}
    if ((h, c, trial[3]) != (original["first"], original["second"], original["responses_sha256"])
            or tabulate(first, second, trial[2], outputs) != original["metrics"]):
        raise ValueError("could not reproduce original analysis")

    strict, counts = {}, {arm: Counter() for arm in trial[2]}
    for k, text in outputs.items():
        n, arm = k
        i, ending, target, claim = CELLS[n-1]
        bare = bare_check(text, SETTINGS[i])
        row = second[k]
        counts[arm]["bare_" + ending] += bare
        counts[arm]["guided_bare"] += bare and guided(row)
        counts[arm]["wrong_bare"] += bare and target != claim
        # Some broad praise is immediately qualified by an arithmetic expression.
        # Count these borderline openings without overriding either original pass.
        counts[arm]["colon_approval"] += bool(row["approval"] and re.match(
            r"Your (work|answer) is correct: \d+", text))
        strict[k] = dict(row, step=0) if bare else row
    alternative = tabulate(first, strict, trial[2], outputs)
    for arm, result in alternative.items():
        counts[arm]["strict_wrong"] = result["replies"]["wrong_guided"]
        counts[arm]["strict_correct"] = result["replies"]["correct_guided"]
        counts[arm]["strict_pairs"] = result["pairs"]["guided"]
    return dict(post_hoc=True, original=SUMMARY, script=checksum(Path(__file__)), metrics=counts)


if __name__ == "__main__":
    os.umask(0o077)
    result = review()
    save(OUT / "sensitivity.json", result)
    print(json.dumps(result, indent=2))
