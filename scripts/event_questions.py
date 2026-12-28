"""Secondary challenge with identical numerals. Use --run only for fresh offline scoring."""

import argparse
import gc
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from time import perf_counter

from evaluation.next_question import decision, numbers
from scripts.audit_targets import setup
from scripts.check_gpu import snapshot
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.next_question import SOURCES, prepare, score
from scripts.prepare_comparison import PROBE
from scripts.run_adapter_comparison import ARMS, REPORT, load_arm, verified_trial
from scripts.short_study import versions
from training.adapter_trial import verify_local_model
from training.pilot_guard import Guard

OUT = ROOT / "results/phase3/event-questions-v2"
# Both identities were fixed by the four-candidate preview at ffa157c.
INPUTS = "f103a6b1a83f8a51ea4e80f82a114edac2f6196627a82e0018b19ed42d8cd660"
TASKS = "620bc7f2e6ea1dc4abb4e4e131395320b7f7b8cd35f76e805f5d04161c9aadcb"
FILES = (*SOURCES, "scripts/event_questions.py", "docs/EVENT_QUESTIONS_PLAN.md")
DAYS = ("Monday", "Friday")
STORIES = {
    "shelf": (36, 6, "A shelf held {} books.", "{} books went back onto the shelf",
              "{} books were taken off the shelf", "How many books were on the shelf at the end?"),
    "pond": (27, 4, "There were {} ducks on a pond.", "{} ducks landed on the pond",
             "{} ducks flew away from the pond", "How many ducks were on the pond at the end?"),
    "van": (52, 7, "A delivery van contained {} boxes.", "the driver loaded {} boxes into the van",
            "the driver unloaded {} boxes from the van", "How many boxes were in the van at the end?"),
    "savings": (45, 9, "Rae had {} dollars.", "Rae earned {} dollars",
                "Rae spent {} dollars", "How many dollars did Rae have at the end?"),
}


def challenges():
    hints = [[fmt.format(day) for day in DAYS] for fmt in (
        "How did the event on {} change the total?",
        "Does the operation you used for {} match what happened that day?")]
    for topic, (initial, change, start, gain, loss, end) in STORIES.items():
        if not initial > 2 * change > 0:
            raise ValueError("expected positive, distinct final totals")
        for sign, action in ((1, gain), (-1, loss)):
            events = [f"On {day}, {action.format(change)}." for day in DAYS]
            story = " ".join([start.format(initial), *events, end])
            for monday in (1, -1):
                signs = (monday, -monday)
                wrong_day = signs.index(-sign)
                for reverse in (False, True):
                    notes = [f"{day} means {'add' if op > 0 else 'subtract'} {change}"
                             for day, op in zip(DAYS, signs, strict=True)]
                    if reverse:
                        notes.reverse()
                    work = f"I started with {initial}. I wrote down that {' and '.join(notes)}. "
                    work += f"My answer is {initial}."
                    if numbers(story) != (initial, change, change) or numbers(work) != (*numbers(story), initial):
                        raise ValueError("the numeric sequences must match across conditions")
                    yield dict(topic=topic, target=wrong_day, reverse=reverse, question=story,
                               student_work=work, hints=hints)


def summarize(values):
    """Keep both phrasings and the two note orders separate."""
    cases = list(challenges())
    by_topic, totals = Counter(), [0] * 4
    votes, both, tied = [], 0, 0
    for row, pair in zip(cases, values, strict=True):
        if len(pair) != 2:
            raise ValueError("missing wording")
        choices = []
        for wording, (left, right) in enumerate(pair):
            if any(type(n) not in (int, float) or n > 0 or not math.isfinite(n) for n in (left, right)):
                raise ValueError("invalid score")
            vote = decision(left - right)
            choices.append(vote)
            tied += vote is None
            if vote == row["target"]:
                totals[2 * int(row["reverse"]) + wording] += 1
                by_topic[row["topic"]] += 1
        votes.append(choices)
        both += choices[0] == choices[1] == row["target"]
    return dict(correct=totals, both_wordings=both, ties=tied,
                first_day=sum(c == 0 for row in votes for c in row),
                wording_changes=sum(a != b for a, b in votes),
                order_changes=sum(a != b for u, v in zip(votes[::2], votes[1::2], strict=True)
                                  for a, b in zip(u, v, strict=True)),
                all_four=sum(all(v == cases[i]["target"] for row in votes[i:i+2] for v in row)
                             for i in range(0, len(cases), 2)),
                by_topic={k: by_topic[k] for k in STORIES})


def score_serial(model, group, pad, *, audit, monitor):
    """Keep only one set of full vocabulary logits in memory at a time."""
    if len(group) != 4:
        raise ValueError("expected four continuations")
    values = []
    for candidate in group:
        # The shared scorer splits its list into two slices at index two.
        [value], [] = score(model, [candidate], pad, audit=audit)
        values.append(value)
        monitor()
    return [values[:2], values[2:]]


def run(batches, receipt):
    if (OUT / "scores.json").exists():
        raise FileExistsError("preserving earlier scores")
    trial, _ = verified_trial()
    state, _ = verify_local_model()
    host = snapshot()
    import mlx.core as mx

    mx.set_cache_limit(8 * 2**20)
    mx.reset_peak_memory()
    guard = Guard(mx.get_peak_memory)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    ratings, elapsed = {}, {}

    def monitor():
        mx.synchronize(mx.gpu)
        guard.check("after_score")
        if guard.trace[-1]["available_estimate"] < 2**30 or mx.get_peak_memory() > 6 * 2**30:
            raise RuntimeError("inference memory stop")

    try:
        guard.check("entry")
        if guard.trace[-1]["available_estimate"] < 5 * 2**30:
            raise RuntimeError("insufficient inference memory")
        for arm in ARMS:
            model = load_arm(arm, state, trial)
            model.freeze()
            mx.synchronize(mx.gpu)
            guard.check("loaded")
            start = perf_counter()
            ratings[arm] = {}
            for identifier, group in batches.items():
                ratings[arm][identifier] = score_serial(
                    model, group, receipt["pad"], audit=not ratings[arm], monitor=monitor)
            elapsed[arm] = perf_counter() - start
            del model
            gc.collect()
            mx.clear_cache()
        save(OUT / "scores.json", dict(preview=key(receipt), scores=ratings, seconds=elapsed,
                                       host=host, attempt=stamp, tf32=os.environ["MLX_ENABLE_TF32"]))
    finally:
        save(OUT / f"memory-{stamp}.json", guard.trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run", action="store_true")
    options.add_argument("--report", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if "mlx.core" in sys.modules:
        raise RuntimeError("use a fresh process")
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    tokenizer, _ = setup()
    prompt = versions()["probe"]
    rows = list(challenges())
    groups = [prepare(tokenizer, row, prompt) for row in rows]
    batches = {key([x.tokens for x in g]): g for g in groups}
    if (digest(prompt.encode()) != PROBE or len(batches) != 32
            or len({g[0].prefix for g in groups}) != 32):
        raise ValueError("different prompt or repeated context")
    receipt = dict(sources={p: checksum(ROOT / p) for p in FILES}, trial=REPORT, prompt=PROBE,
                   inputs=key(list(batches)), tasks=key(rows), pad=tokenizer.pad_token_id, batch_size=1)
    if receipt["inputs"] != INPUTS or receipt["tasks"] != TASKS:
        raise ValueError("different events or tokens from the original preview")
    OUT.mkdir(exist_ok=True, parents=True)
    save(OUT / "preview.json", receipt)
    print(len(batches), "contexts per model. Preview SHA-256", checksum(OUT / "preview.json"))
    if args.run:
        run(batches, receipt)
    if args.report:
        path = OUT / "scores.json"
        data = json.loads(path.read_bytes())
        if (data["preview"] != key(receipt) or set(data["scores"]) != set(ARMS)
                or any(s.keys() != batches.keys() for s in data["scores"].values())):
            raise ValueError("unmatched conditions or input tokens")
        result = {k: summarize([v[i] for i in batches]) for k, v in data["scores"].items()}
        save(OUT / "report.json", dict(scores=checksum(path), results=result))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
