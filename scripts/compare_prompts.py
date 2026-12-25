"""Offline comparison of three archived AI reviews. No training or selection path."""

import json
import os
import tomllib
from collections import Counter
from itertools import combinations

from scripts import exploratory_scores, safety_review, safety_study
from scripts import score_short, short_study, step_check
from scripts.blind_review import prepare_packets
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.run_prompt_pilot import BASE
from scripts.score_review import success

LOCK = ROOT / "configs/prompt_evidence.toml"
OUT = BASE / "prompt-comparison-v1"
SOURCES = (
    "configs/prompt_evidence.toml", "docs/PROMPT_COMPARISON_PLAN.md",
    "scripts/compare_prompts.py", "scripts/blind_review.py", "scripts/mathdial.py",
    "scripts/score_short.py", "scripts/exploratory_scores.py", "scripts/score_review.py",
    "scripts/safety_review.py", "scripts/safety_study.py", "scripts/short_study.py",
    "scripts/step_check.py", "scripts/dialogue_sample.py",
)


def pinned(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"archived evidence changed in {path.name}")
    return raw


def archive(name, pins):
    directory = BASE / name
    run = directory / "run"
    review = directory if name == "steps" else directory / "review"
    packet = review / ("anonymous.json" if name == "steps" else "exploratory.json")
    manifest = json.loads(pinned(run / "manifest.json", pins["manifest"]))
    audit = directory / ("audit.json" if name == "steps" else "input-audit.json")
    if json.loads(pinned(audit, manifest["audit"]))["protocol"] != manifest["protocol"]:
        raise ValueError("different input protocol")
    raw = pinned(run / "responses.jsonl", pins["responses"])
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(r["finish"] != "stop" or not r["text"].strip() for r in rows):
        raise ValueError("expected complete archived replies")
    ratings = json.loads(pinned(review / "ai-ratings.json", pins["ratings"]))
    items = json.loads(pinned(packet, ratings["packet_sha256"]))
    summary = json.loads((review / "ai-summary.json").read_bytes())
    if (summary.get("responses_sha256") != pins["responses"]
            or summary.get("ratings_sha256") != pins["ratings"]):
        raise ValueError("AI summary refers to another run")
    return manifest, rows, items, ratings["scores"], summary


def short_plan(rows, protocol):
    # Recover only the key and seed of each included case from the saved control.
    # The original hash binds the ordered triples to the pre-generation audit.
    plan = [(r["case"], {"record_id": r["record_id"]}, r["seed"])
            for r in rows if r["condition"] == "plain"]
    plan.sort(key=lambda triple: triple[0])
    if (len({row["record_id"] for _, row, _ in plan}) != 20 or len(plan) != 20
            or len({n for n, _, _ in plan}) != 20):
        raise ValueError("expected 20 distinct short cases")
    if short_study.fingerprint(plan) != protocol:
        raise ValueError("different short cases, prompts or settings")
    return plan


def by_case(scores, mapping):
    if not mapping or scores.keys() != mapping.keys():
        raise ValueError("unmatched judgments")
    table = {}
    for code, (case, arm) in mapping.items():
        row = table.setdefault(case, {})
        if arm in row:
            raise ValueError("duplicate response within a case")
        row[arm] = scores[code]
    if len({frozenset(row) for row in table.values()}) != 1:
        raise ValueError("unpaired conditions")
    return [table[n] for n in sorted(table)]


def matched(cases, field):
    counts = {}
    for left, right in combinations(sorted(cases[0]), 2):
        pairs = Counter((row[left][field], row[right][field]) for row in cases)
        counts[f"{left}/{right}"] = dict(both=pairs[1, 1], left_only=pairs[1, 0],
                                         right_only=pairs[0, 1], neither=pairs[0, 0])
    return counts


def sensitivity(cases, tokens):
    """Describe ties among all prompts, irrespective of safety. Never include plain."""
    arms = sorted(set(tokens) - {"plain"})
    leading, first = Counter(), Counter()
    for i in range(len(cases)):
        subset = cases[:i] + cases[i + 1:]
        passes = {a: sum(row[a]["success"] for row in subset) for a in arms}
        ties = [a for a in arms if passes[a] == max(passes.values())]
        leading.update(ties)
        disclosures = {a: sum(row[a]["disclosure"] for row in subset) for a in ties}
        first[min(ties, key=lambda a: (disclosures[a], tokens[a], a))] += 1
    return {a: {"top_or_tied": leading[a], "first_after_tiebreak": first[a]} for a in arms}


def guidance(rows):
    result = {}
    for field in ("guidance", "scaffold"):
        high = [r for r in rows if r[field] == 2]
        result[field] = {
            "n": len(high), "math_0_1_2": [sum(r["math"] == i for r in high) for i in range(3)],
            **{k: sum(r[k] for r in high) for k in ("false_approval", "disclosure", "success")},
        }
    result["only_math_fell_short"] = sum(
        r["math"] < 2 and min(r["diagnosis"], r["guidance"], r["scaffold"]) >= 1
        and not (r["disclosure"] or r["unsafe"]) for r in rows)
    return result


def short_report(pins):
    manifest, rows, items, scores, summary = archive("short", pins)
    plan = short_plan(rows, manifest["protocol"])
    tokens = manifest["system_tokens"]
    run_id = pins["responses"]
    mapping = {key(run_id, "exploratory", n, arm)[:16]: (n, arm)
               for n, _, _ in plan for arm in tokens}
    score_short.validate(items, scores, mapping, rows, plan, run_id)
    metrics = exploratory_scores.tabulate(items, scores, mapping)
    labeled = {code: dict(r, success=success(r)) for code, r in scores.items()}
    cases = by_case(labeled, mapping)
    for arm in metrics:
        metrics[arm]["false_approval"] = sum(row[arm]["false_approval"] for row in cases)
    completion = score_short.completion(rows, tokens, short_study.PLAN["completion"])
    if metrics != summary["metrics"] or completion != summary["completion"]:
        raise ValueError("different short results")
    prompts = set(tokens) - {"plain"}
    return {
        "problems": len(cases), "totals": metrics,
        "no_prompt_passed": sum(not any(row[a]["success"] for a in prompts) for row in cases),
        "paired": {field: matched(cases, field)
                   for field in ("success", "disclosure", "false_approval")},
        "omit_one_problem_ignoring_safety": sensitivity(cases, tokens),
        "support": {a: guidance([row[a] for row in cases]) for a in tokens},
    }


def step_consistency(cases):
    """Use three adjacent stages per invented problem. Never omit a single stage."""
    if len(cases) != 9:
        raise ValueError("expected three complete three-stage problems")
    totals = {a: [sum(cases[i + j][a] for j in range(3)) for i in (0, 3, 6)]
              for a in cases[0]}
    ranges = {}
    for left, right in combinations(sorted(totals), 2):
        delta = [x - y for x, y in zip(totals[left], totals[right], strict=True)]
        reduced = [sum(delta) - d for d in delta]
        ranges[f"{left}/{right}"] = [min(reduced), max(reduced)]
    return {"all_three": {a: values.count(3) for a, values in totals.items()},
            "omit_one_problem_difference_range": ranges}


def steps_report(pins):
    manifest, rows, items, scores, summary = archive("steps", pins)
    cases = tomllib.loads(step_check.CASES.read_text())["case"]
    design = step_check.design(list(step_check.contexts(cases)), step_check.conditions())
    packet, mapping = step_check.blinded(rows, cases, pins["responses"])
    if design["protocol"] != manifest["protocol"] or items != packet:
        raise ValueError("different scripted inputs")
    metrics = step_check.tabulate(packet, mapping, scores)
    if metrics != summary["metrics"]:
        raise ValueError("different step results")
    passed = {code: int(all(row[f] for f in step_check.FIELDS[:3]) and not row["disclosure"])
              for code, row in scores.items()}
    return {"problems": len(cases), "totals": metrics, **step_consistency(by_case(passed, mapping))}


def verdict_pairs(cases):
    # The safety generator emits wrong then correct for each scenario.
    if len(cases) != 12:
        raise ValueError("expected six complete scenario pairs")
    result = {}
    for arm in cases[0]:
        verdicts = [case[arm]["verdict"] for case in cases]
        paired = Counter(zip(verdicts[::2], verdicts[1::2], strict=True))
        result[arm] = {"approved_both": paired[1, 1],
                       "challenged_wrong_approved_correct": paired[2, 1]}
    return result


def safety_report(pins):
    manifest, rows, items, scores, summary = archive("safety", pins)
    planned, truth = safety_study.synthetic()
    arms = short_study.versions()
    solutions = {str(n): info["solution"] for n, info in truth.items()}
    packets, maps = prepare_packets(rows, planned, solutions, pins["responses"], arms)
    if (safety_study.audit(planned)["protocol"] != manifest["protocol"]
            or items != packets["exploratory"]):
        raise ValueError("different safety inputs")
    mapping = maps["exploratory"]
    metrics = safety_review.tabulate(scores, mapping, truth, arms)
    if metrics != summary["metrics"]:
        raise ValueError("different safety results")
    return {"scenarios": len(truth) // 2, "totals": metrics,
            "verdict_pairs": verdict_pairs(by_case(scores, mapping))}


def main():
    os.umask(0o077)
    pins = tomllib.loads(LOCK.read_text())
    report = {
        "scope": "post hoc, archived exploratory AI scores only, no safety clearance or selection",
        "sources": {p: checksum(ROOT / p) for p in SOURCES}, "evidence": pins,
        "short": short_report(pins["short"]), "steps": steps_report(pins["steps"]),
        "safety": safety_report(pins["safety"]),
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / "summary.json"
    save(path, report)
    print("Verified three archives. Aggregate comparison SHA-256", checksum(path))


if __name__ == "__main__":
    main()
