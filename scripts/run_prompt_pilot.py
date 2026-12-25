"""Run a small offline A / candidate comparison. No optimizer or test-set path."""

import json
import os
import resource
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from time import perf_counter

from scripts.check_gpu import snapshot
from scripts.convert_qwen import verify_conversion
from scripts.data_store import load_development
from scripts.fetch_qwen import CONVERTED, ROOT, checksum
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import PILOT, cases, prompt_ids, prompts, protocol
from scripts.smoke_test import STUDY

BASE = ROOT / "results/phase3"
RUN = BASE / "pilot"
POLICY = STUDY["evaluation"]


def planned_cases(audit):
    if audit["protocol"] != protocol():
        raise ValueError("pilot differs from the input audit")
    planned = cases(load_development("prompt"))
    if key([(n, r["record_id"], s) for n, r, s in planned]) != audit["cases_digest"]:
        raise ValueError("practice set changed")
    return planned


def generate(model, tokenizer, ids, seed, limit):
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.synchronize(mx.gpu)
    mx.random.seed(seed)
    mx.reset_peak_memory()
    sampler = make_sampler(temp=POLICY["temperature"], top_p=POLICY["top_p"],
                           top_k=POLICY["top_k"], min_p=POLICY["min_p"])
    start = perf_counter()
    texts, tokens, logp = [], [], []
    first = None
    for response in stream_generate(model, tokenizer, ids, max_tokens=limit, sampler=sampler):
        if first is None and response.text.strip():
            first = perf_counter() - start
        tokens.append(response.token)
        logp.append(response.logprobs[response.token])
        texts.append(response.text)
    mx.synchronize(mx.gpu)
    seconds = perf_counter() - start
    if (not 1 <= len(tokens) <= limit or not mx.all(mx.isfinite(mx.stack(logp))).item()
            or response.finish_reason not in {"length", "stop"}):
        raise RuntimeError("invalid generation")
    return {
        "text": "".join(texts), "seed": seed, "prompt_tokens": len(ids),
        "input_digest": key(ids), "tokens": len(tokens), "output_digest": key(tokens),
        "finish": response.finish_reason, "seconds": seconds, "first_text_s": first,
        "mlx_peak_bytes": mx.get_peak_memory(),
    }


def summary(responses, conditions):
    result = {}
    for label in conditions:
        subset = [r for r in responses if r["condition"] == label]
        result[label] = {
            "calls": len(subset),
            "empty": sum(not r["text"].strip() for r in subset),
            "finish": dict(Counter(r["finish"] for r in subset)),
            "median_generated_tokens": median(r["tokens"] for r in subset),
            "median_seconds": median(r["seconds"] for r in subset),
            "peak_mlx_bytes": max(r["mlx_peak_bytes"] for r in subset),
        }
    return result


def run(out_dir, audit_file, audit, planned, conditions, render_ids, *, show_results=True):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.umask(0o077)
    if out_dir.exists():
        raise FileExistsError("preserving the previous run")
    checkpoint = verify_conversion()
    lock = json.loads((ROOT / "configs/qwen.lock.json").read_bytes())
    if checkpoint["sha256"] != lock["phase3_conversion_sha256"]:
        raise ValueError("different Phase 3 conversion")
    for name, sha in audit["tokenizer"].items():
        if checkpoint["sha256"][name] != sha:
            raise ValueError("tokenizer differs from the audit")
    host = snapshot()
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(128 * 1024**2)
    mx.reset_peak_memory()
    t0 = perf_counter()
    model, tokenizer = load(str(CONVERTED), trust_remote_code=False,
                            tokenizer_config={"local_files_only": True, "trust_remote_code": False})
    mx.synchronize(mx.gpu)
    load_time = perf_counter() - t0
    stops = set(tokenizer.eos_token_ids)
    if stops != {151645, 151643} or digest(tokenizer.chat_template.encode()) != audit["template_digest"]:
        raise ValueError("unexpected stop policy or chat template")
    fixture = {"question": "How many dots are in two rows of four?",
               "student_work": "I added two and four and got six."}
    synthetic_ids = render_ids(tokenizer, fixture, conditions["hint"])
    repeats = [generate(model, tokenizer, synthetic_ids, 101, 16) for _ in range(2)]
    if repeats[0]["output_digest"] != repeats[1]["output_digest"]:
        raise RuntimeError("fixed-seed synthetic replay failed")
    lengths = {name: len(tokenizer.encode(value, add_special_tokens=False)) if value else 0
               for name, value in conditions.items()}
    manifest = {
        "host": host, "protocol": audit["protocol"], "sampler": {
            k: POLICY[k] for k in ("temperature", "top_p", "top_k", "min_p", "max_tokens")
        }, "system_tokens": lengths, "stop_ids": sorted(stops),
        "seed_replay": repeats[0]["output_digest"], "load_seconds": load_time,
        "runner": checksum(ROOT / "scripts/run_prompt_pilot.py"),
        "conversion": checksum(CONVERTED.parent / "conversion.json"),
        "dependencies": checksum(ROOT / "uv.lock"), "audit": checksum(audit_file),
    }
    out_dir.mkdir()
    (out_dir / "manifest.json").write_bytes(encode(manifest))
    print(f"Template, stopping and seed replay passed. Running {len(planned)} groups.", flush=True)
    responses = []
    with (out_dir / "responses.jsonl").open("xb") as out:
        for ordinal, (n, row, seed) in enumerate(planned, 1):
            order = sorted(conditions, key=lambda name: key(PILOT["seed"], "order", n, name))
            for name in order:
                ids = render_ids(tokenizer, row, conditions[name])
                record = {"case": n, "record_id": row["record_id"], "condition": name}
                try:
                    record.update(generate(model, tokenizer, ids, seed, POLICY["max_tokens"]))
                except Exception as error:
                    out.write(encode(dict(record, failure=type(error).__name__)))
                    raise
                out.write(encode(record))
                out.flush()
                responses.append(record)
            print(f"Completed {ordinal}/{len(planned)} groups", flush=True)
    result = {
        "utc_end": datetime.now(timezone.utc).isoformat(), "conditions": summary(responses, conditions),
        "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "responses_sha256": checksum(out_dir / "responses.jsonl"),
    }
    (out_dir / "summary.json").write_bytes(encode(result))
    if show_results:
        print(json.dumps(result, indent=2))


def main():
    path = BASE / "input-audit.json"
    audit = json.loads(path.read_bytes())
    run(RUN, path, audit, planned_cases(audit), prompts(), prompt_ids)


if __name__ == "__main__":
    main()
