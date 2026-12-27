"""Review ten controls and thirty existing anonymous replies locally. Defaults to a preview."""

import argparse
import json
import os
import resource
import time
import tomllib
from datetime import datetime, timezone

from evaluation.olmo_controls import controls
from evaluation.olmo_review import INPUT_LIMIT, ORDER_SEED, cohort, prompt_ids
from scripts.check_gpu import snapshot
from scripts.check_headroom import sample
from scripts.dialogue_sample import save
from scripts.evaluate_checks import BASE, PINS, folder, read
from scripts.fetch_olmo import SOURCE, verify
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import key

OUT = BASE / "olmo-review-v1"
PRACTICE = folder("short") / "exploratory.json"
SEED = 17
LIMIT = 160
GIB = 2**30
SOURCES = ("evaluation/olmo_controls.py", "evaluation/olmo_instructions.txt",
           "evaluation/olmo_review.py", "scripts/fetch_olmo.py", "scripts/run_olmo.py",
           "scripts/score_olmo.py", "scripts/score_review.py", "scripts/review_status.py",
           "scripts/evaluate_checks.py", "scripts/check_headroom.py", "configs/olmo.lock.json",
           "evaluation/response_checks.py", "scripts/check_gpu.py", "scripts/mathdial.py",
           "scripts/fetch_qwen.py", "scripts/dialogue_sample.py", "scripts/blind_review.py",
           "configs/response_checks.toml", "configs/review_packets.toml",
           "docs/OLMO_REVIEW_PLAN.md", "uv.lock")


def inputs():
    pin = tomllib.loads(PINS.read_text())["short"]["packet"]
    practice = cohort(read(PRACTICE, pin))
    invented, _ = controls()
    replay = invented[0] | {"id": "replay"}
    return invented + [replay] + practice


def plan(items):
    if len(items) != 41 or len({x["id"] for x in items}) != 41:
        raise ValueError("only the planned 41 calls are supported")
    return {"sources": {p: checksum(ROOT / p) for p in SOURCES},
            "packet_sha256": checksum(PRACTICE), "ordered_inputs": key(items),
            "order_seed": ORDER_SEED, "generation_seed": SEED, "max_tokens": LIMIT,
            "max_input_tokens": INPUT_LIMIT, "temperature": 0, "prefill": 128}


def watch(trace, stage, peak=0, *, read_sample=sample):
    row = read_sample()
    trace.append(dict(row, stage=stage, mlx_peak_bytes=peak))
    if row["pressure_code"] != 1 or row["available_estimate"] < (6.5 if stage == "entry" else 1) * GIB:
        raise RuntimeError("insufficient available memory or elevated pressure")
    if peak > 6 * GIB:
        raise RuntimeError("reviewer MLX memory limit exceeded")
    if (len(trace) >= 3 and trace[-3]["swap_used"] < trace[-2]["swap_used"] < row["swap_used"]):
        raise RuntimeError("successive swap increases")


def generate(model, tokenizer, ids):
    import mlx.core as mx
    from mlx_lm.generate import generate_step, generation_stream
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(SEED)
    mx.synchronize(mx.gpu)
    start = time.perf_counter()
    tokens, probs = [], []
    finish = "length"
    # Use the lower-level generator, leaving the wired memory limit alone.
    for token, logprobs in generate_step(mx.array(ids), model, sampler=make_sampler(temp=0),
                                        max_tokens=LIMIT, prefill_step_size=128):
        tokens.append(token)
        probs.append(logprobs[token])
        if token in tokenizer.eos_token_ids:
            finish = "stop"
            break
    mx.synchronize(generation_stream)
    seconds = time.perf_counter() - start
    if not 1 <= len(tokens) <= LIMIT or not mx.all(mx.isfinite(mx.stack(probs))).item():
        raise RuntimeError("invalid reviewer generation")
    text = tokenizer.decode(tokens[:-1] if finish == "stop" else tokens)
    return dict(input_digest=key(ids), prompt_tokens=len(ids), output_digest=key(tokens),
                generated_tokens=len(tokens), text=text, finish=finish,
                seconds=seconds, mlx_peak_bytes=mx.get_peak_memory())


def run(items, protocol, checkpoint):
    if (OUT / "calls.json").exists():
        raise FileExistsError("preserving the existing review")
    trace = []
    attempts = OUT / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = attempts / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir()
    report = dict(protocol=protocol, checkpoint=checkpoint, memory=trace, status="incomplete")
    calls = []
    try:
        for i in range(3):
            if i:
                time.sleep(2)
            watch(trace, "entry")
        report["host"] = snapshot()
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(64 * 2**20)
        mx.reset_peak_memory()
        start = time.perf_counter()
        model, tokenizer = load(str(SOURCE), trust_remote_code=False,
                                tokenizer_config={"local_files_only": True, "trust_remote_code": False})
        mx.synchronize(mx.gpu)
        report["load_seconds"] = time.perf_counter() - start
        watch(trace, "loaded", mx.get_peak_memory())
        if (set(tokenizer.eos_token_ids) != {100257, 100265} or len(model.layers) != 32
                or model.layers[0].self_attn.q_proj.bits != 4
                or tokenizer.chat_template != (SOURCE / "chat_template.jinja").read_text()):
            raise RuntimeError("unexpected reviewer model, template or stop tokens")
        prompts = [prompt_ids(tokenizer, x) for x in items]
        if prompts[0] != prompts[10]:
            raise ValueError("control replay changed")
        for i, (item, ids) in enumerate(zip(items, prompts, strict=True), 1):
            row = generate(model, tokenizer, ids) | {"id": item["id"]}
            calls.append(row)
            save(attempt / f"{i:02}.json", row)
            watch(trace, f"after_{i}", mx.get_peak_memory())
            if i == 11 and calls[0]["output_digest"] != row["output_digest"]:
                raise RuntimeError("control replay differed")
            print(f"{i}/{len(items)} reviewer calls saved", flush=True)
        report.update(status="complete", calls=calls, attempt=attempt.name)
        save(OUT / "calls.json", report)
        print("Private calls SHA-256", checksum(OUT / "calls.json"))
    finally:
        save(attempt / "status.json", dict(status=report["status"], completed=len(calls),
                                          memory=trace, protocol=protocol,
                                          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start the bounded, offline reviewer")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    items = inputs()
    protocol = plan(items)
    checkpoint = verify()
    if checkpoint != read(SOURCE.parent / "olmo-source.json"):
        raise ValueError("different reviewer receipt")
    if args.run:
        run(items, protocol, checkpoint)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(SOURCE), local_files_only=True, trust_remote_code=False)
        sizes = [len(prompt_ids(tok, item)) for item in items]
        print(json.dumps(dict(calls=len(items), input_tokens=[min(sizes), max(sizes)],
                              protocol=key(protocol), revision=checkpoint["revision"]), indent=2))


if __name__ == "__main__":
    main()
