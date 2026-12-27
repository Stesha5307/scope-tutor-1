"""Read-only, synthetic next-question ranking. Preview by default. No sampling or training."""

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timezone
from time import perf_counter

from evaluation.next_question import analyze, cases
from scripts.audit_targets import check_mask, setup
from scripts.check_gpu import snapshot
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prepare_comparison import PROBE
from scripts.prompt_inputs import user_message
from scripts.run_adapter_comparison import ARMS, REPORT, load_arm, verified_trial
from scripts.short_study import REQUEST, render_ids, versions
from training.adapter_trial import verify_local_model
from training.examples import render
from training.loss import batch_arrays, loss_from_logits
from training.pilot_guard import Guard

OUT = ROOT / "results/phase3/next-question-v1"
SOURCES = ("docs/NEXT_QUESTION_PLAN.md", "evaluation/next_question.py", "scripts/next_question.py",
           "scripts/run_adapter_comparison.py", "scripts/adapter_trial.py", "scripts/check_headroom.py",
           "scripts/check_gpu.py", "training/adapter_trial.py", "training/pilot_guard.py",
           "training/loss.py", "training/examples.py", "training/targets.py",
           "scripts/short_study.py", "scripts/prompt_inputs.py", "scripts/audit_targets.py",
           "scripts/prepare_comparison.py", "scripts/mathdial.py", "configs/study.toml",
           "configs/adapter_trial.toml", "configs/qwen.lock.json", "prompts/probe.txt", "uv.lock")


def prepare(tokenizer, row, prompt):
    first = user_message(row) + "\n" + REQUEST
    chat = [dict(role="system", content=prompt), dict(role="user", content=first)]
    prefix = tuple(render_ids(tokenizer, row, prompt))
    group = []
    for pair in row["hints"]:
        for question in pair:
            example = render(tokenizer, chat + [dict(role="assistant", content=question)])
            if example.prefix != prefix or len(example.tokens) > 256:
                raise ValueError("different prefix or overlong continuation")
            check_mask(example, tokenizer.pad_token_id)
            group.append(example)
    if (len({x.teacher for x in group}) != 4
            or any(len(a.teacher) != len(b.teacher) for a, b in zip(group[::2], group[1::2], strict=True))):
        raise ValueError("need four distinct questions in equal-length pairs")
    return group


def preview():
    tokenizer, _ = setup()
    prompt = versions()["probe"]
    if digest(prompt.encode()) != PROBE:
        raise ValueError("different Probe prompt")
    rows = list(cases())
    groups = [prepare(tokenizer, row, prompt) for row in rows]
    if len(groups) != 72 or len({g[0].prefix for g in groups}) != 72:
        raise ValueError("expected 48 distinct submissions and 24 neutral inputs")
    packed = [[(x.prefix, x.teacher, x.suffix) for x in group] for group in groups]
    lengths = [len(x.tokens) for group in groups for x in group]
    receipt = dict(sources={name: checksum(ROOT / name) for name in SOURCES}, cases=key(rows),
                   inputs=key(packed), trial=REPORT, pad=tokenizer.pad_token_id, prompt=PROBE,
                   count=len(lengths), lengths=[min(lengths), max(lengths)], total=sum(lengths))
    return groups, receipt


def score(model, examples, pad, *, audit=False):
    """Score only the shifted teacher span. The four alternatives share a prefix."""
    import mlx.core as mx

    tokens, mask = batch_arrays(examples, pad_id=pad, max_length=256)
    start = len(examples[0].prefix) - 1
    stop = start + max(len(x.teacher) for x in examples)
    logits = model(tokens[:, :-1])
    window = logits[:, start:stop, :].astype(mx.float32)
    correct = mx.take_along_axis(window, tokens[:, start + 1:stop + 1, None], axis=-1)
    logp = correct.squeeze(-1) - mx.logsumexp(window, axis=-1)
    means = mx.where(mask[:, start:stop], logp, 0.0).sum(axis=1) / mask.sum(axis=1)
    values = means.tolist()
    if not mx.all(mx.isfinite(means)).item():
        raise ValueError("nonfinite candidate score")
    if audit:
        for i, value in enumerate(values):
            expected = -loss_from_logits(logits[i:i+1], tokens[i:i+1], mask[i:i+1]).item()
            if abs(value - expected) > 1e-5:
                raise ValueError("candidate scores differ from full masked loss")
    return [values[:2], values[2:]]


def run(groups, receipt):
    if (OUT / "scores.json").exists():
        raise FileExistsError("preserving earlier scores")
    trial, _ = verified_trial()
    state, _ = verify_local_model()
    host = snapshot()
    import mlx.core as mx

    mx.set_cache_limit(64 * 2**20)
    mx.reset_peak_memory()
    guard = Guard(mx.get_peak_memory)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    results, times = {}, {}
    try:
        guard.check("entry")
        if guard.trace[-1]["available_estimate"] < 5 * 2**30:
            raise RuntimeError("insufficient headroom for local inference")
        for arm in ARMS:
            model = load_arm(arm, state, trial)
            model.freeze()
            mx.synchronize(mx.gpu)
            guard.check("loaded")
            start = perf_counter()
            results[arm] = []
            for index, batch in enumerate(groups):
                value = score(model, batch, receipt["pad"], audit=index in (0, len(groups)-1))
                mx.synchronize(mx.gpu)
                results[arm].append(dict(input=key([x.tokens for x in batch]), values=value))
                guard.check("after_score")
                if guard.trace[-1]["available_estimate"] < 2**30 or mx.get_peak_memory() > 6 * 2**30:
                    raise RuntimeError("insufficient headroom during scoring")
            times[arm] = perf_counter() - start
            del model
            gc.collect()
            mx.clear_cache()
            print(arm, len(results[arm]), "contexts scored", flush=True)
        save(OUT / "scores.json", dict(preview=key(receipt), host=host, attempt=stamp,
                                      scores=results, seconds=times, tf32=os.environ["MLX_ENABLE_TF32"]))
    finally:
        save(OUT / f"memory-{stamp}.json", guard.trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="score the fixed local models once")
    mode.add_argument("--report", action="store_true", help="check and summarize saved scores only")
    args = parser.parse_args()
    os.umask(0o077)
    if "mlx.core" in sys.modules:
        raise RuntimeError("start a fresh process")
    os.environ.update(MLX_ENABLE_TF32="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    groups, receipt = preview()
    OUT.mkdir(exist_ok=True, parents=True)
    save(OUT / "preview.json", receipt)
    print(receipt["count"], "questions per model, length range", receipt["lengths"],
          "preview SHA-256", checksum(OUT / "preview.json"), flush=True)
    if args.run:
        run(groups, receipt)
    if args.report:
        path = OUT / "scores.json"
        data = json.loads(path.read_bytes())
        if data["preview"] != key(receipt) or set(data["scores"]) != set(ARMS):
            raise ValueError("different inputs or conditions")
        result = {}
        for arm, rows in data["scores"].items():
            if [r["input"] for r in rows] != [key([x.tokens for x in g]) for g in groups]:
                raise ValueError("unmatched or reordered continuations")
            result[arm] = analyze([r["values"] for r in rows])
        save(OUT / "report.json", dict(scores=checksum(path), results=result))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
