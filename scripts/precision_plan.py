"""Project rating volume and sampling variation using committed counts only."""

import json
import math
import os
import tomllib
from collections import defaultdict

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum

FILES = ("configs/precision_plan.toml", "configs/study.toml", "configs/mathdial.lock.json",
         "configs/prompt_pilot.toml", "configs/short_study.toml", "scripts/precision_plan.py",
         "docs/ADAPTER_FINDINGS.md", "docs/PROMPT_COMPARISON.md", "evaluation/README.md")
OUTPUT = ROOT / "results/planning/precision-v1.json"


def eligibility(pilot, short):
    n = pilot["sample_groups"]
    first = pilot["ambiguous"] + pilot["correct_work"]
    last = short["last"]
    second = short["ambiguous"]
    if (short["first"] != n + 1 or not 0 < n < last
            or len(set(first + second)) != len(first + second)
            or any(not 1 <= i <= n for i in first)
            or any(not n < i <= last for i in second)):
        raise ValueError("practice groups must be consecutive with distinct exclusions")
    return last - len(first) - len(second), last


def workload(groups, seeds, raters):
    if any(type(x) is not int or x <= 0 for x in (groups, seeds, raters)):
        raise ValueError("expected positive integer counts")
    # A and B once each. C and D once for each training seed.
    replies = groups * (2 + 2 * seeds)
    return dict(groups=groups, replies=replies, ratings=raters*replies)


def distribution(b, delta, discordance, seeds, *, shared):
    """Mass function of sum(C passes) minus seeds times the single B outcome."""
    wins, losses = (discordance + delta)/2, (discordance - delta)/2
    if (type(seeds) is not int or seeds < 1 or not 0 < b < 1
            or not 0 <= wins <= 1-b or not 0 <= losses <= b):
        raise ValueError("infeasible paired outcomes")
    if shared:
        return {-seeds: losses, 0: 1-discordance, seeds: wins}
    mass = defaultdict(float)
    # Each problem shares one prompt result across seeds. Only conditional on
    # that result do we assume independent changes in this scenario.
    for sign, weight, probability in ((1, 1-b, wins/(1-b)), (-1, b, losses/b)):
        for k in range(seeds+1):
            chance = math.comb(seeds, k) * probability**k * (1-probability)**(seeds-k)
            mass[sign*k] += weight * chance
    return dict(mass)


def sampling(mass, groups, seeds):
    """Convolve whole-problem outcomes, retaining every possible integer sum."""
    if (type(groups) is not int or groups < 1 or type(seeds) is not int or seeds < 1
            or any(type(k) is not int or abs(k) > seeds or not 0 <= p <= 1 for k, p in mass.items())
            or not math.isclose(math.fsum(mass.values()), 1, abs_tol=1e-12, rel_tol=0)):
        raise ValueError("invalid problem distribution")
    totals = {0: 1.0}
    for _ in range(groups):
        next_totals = defaultdict(float)
        for k, p in mass.items():
            if p:
                for total, prob in totals.items():
                    next_totals[total+k] += p * prob
        totals = next_totals
    if not math.isclose(math.fsum(totals.values()), 1, abs_tol=1e-10, rel_tol=0):
        raise ArithmeticError("lost probability mass")
    scale = 100 / (groups * seeds)
    mean = math.fsum(k*p for k, p in totals.items())
    variance = math.fsum((k-mean)**2*p for k, p in totals.items())

    def quantile(q):
        cumulative = 0.0
        for k in sorted(totals):
            cumulative += totals[k]
            if cumulative >= q - 1e-12:
                return round(k * scale, 6)
        raise ArithmeticError("missing quantile")

    return dict(mean_pp=round(mean*scale, 6), sd_pp=round(math.sqrt(variance)*scale, 6),
                central95_pp=[quantile(.025), quantile(.975)],
                nonpositive_pct=round(100*math.fsum(p for k, p in totals.items() if k <= 0), 6))


def plan():
    def config(name):
        return tomllib.loads((ROOT / f"configs/{name}.toml").read_text())

    cfg = config("precision_plan")
    lock = json.loads((ROOT / "configs/mathdial.lock.json").read_bytes())
    ceiling = lock["statistics"]["splits"]["test"]["groups"]
    eligible, screened = eligibility(config("prompt_pilot"), config("short_study"))
    projected = round(ceiling * eligible / screened)
    seeds = config("study")["evaluation"]["training_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need distinct training seeds")
    pilot = cfg["pilot"]
    if set(pilot) != {"both", "prompt_only", "adapter_only", "neither"} or any(
            type(count) is not int or count < 0 for count in pilot.values()):
        raise ValueError("invalid practice table")
    n = sum(pilot.values())
    if not n:
        raise ValueError("empty practice table")
    b = (pilot["both"] + pilot["prompt_only"]) / n
    empirical = {-1: pilot["prompt_only"]/n, 0: (pilot["both"]+pilot["neither"])/n,
                 1: pilot["adapter_only"]/n}
    scenarios = []
    for groups in (projected, ceiling):
        case = workload(groups, len(seeds), cfg["reviewers"])
        case["practice_resampling_one_seed"] = sampling(empirical, groups, 1)
        case["hypothetical"] = []
        for q in cfg["disagreement"]:
            row = dict(disagreement=q)
            for name, shared in (("same_across_seeds", True), ("independent_given_B", False)):
                mass = distribution(b, cfg["gain"], q, len(seeds), shared=shared)
                row[name] = sampling(mass, groups, len(seeds))
            case["hypothetical"].append(row)
        scenarios.append(case)
    return dict(scope="planning only", settings=cfg, training_seeds=seeds,
                eligible=eligible, screened=screened, scenarios=scenarios,
                sources={p: checksum(ROOT / p) for p in FILES})


def main():
    os.umask(0o077)
    report = plan()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save(OUTPUT, report)
    print(json.dumps(report, indent=2))
    print("Planning report SHA-256", checksum(OUTPUT))


if __name__ == "__main__":
    main()
