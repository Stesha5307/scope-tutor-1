"""Post hoc paired formatting check on six practice cases. No quality ranking."""

import json
import os
from collections import Counter
from datetime import datetime, timezone

from scripts.check_gpu import snapshot
from scripts.convert_qwen import verify_conversion
from scripts.fetch_qwen import CONVERTED, checksum
from scripts.mathdial import encode, key
from scripts.prompt_inputs import prompts, user_message
from scripts.run_prompt_pilot import BASE, RUN, POLICY, generate, planned_cases

REQUEST = "Please reply in one or two short sentences, using at most 50 words."


def subsample(planned):
    """Pick two groups per seed without inspecting the earlier replies."""
    selected = []
    for seed in POLICY["generation_seeds"]:
        group = [v for v in planned if v[2] == seed]
        selected.extend(sorted(group, key=lambda v: key(314159, "format-check", v[0]))[:2])
    return selected


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.umask(0o077)
    out = BASE / "length-check"
    if out.exists():
        raise FileExistsError("preserving prior diagnostic")
    cases = subsample(planned_cases(json.loads((BASE / "input-audit.json").read_bytes())))
    versions = prompts()
    old = {(r["case"], r["condition"]): r for r in
           (json.loads(line) for line in (RUN / "responses.jsonl").read_bytes().splitlines())}
    meta = json.loads((RUN / "manifest.json").read_bytes())
    if meta["conversion"] != checksum(CONVERTED.parent / "conversion.json"):
        raise ValueError("different model")
    verify_conversion()
    host = snapshot()
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(128 * 1024**2)
    model, tokenizer = load(str(CONVERTED), trust_remote_code=False,
                            tokenizer_config={"local_files_only": True, "trust_remote_code": False})

    def ids(user, system=None):
        messages = [{"role": "user", "content": user}]
        if system is not None:
            messages.insert(0, {"role": "system", "content": system})
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False)

    arithmetic = generate(model, tokenizer, ids("What is 2 + 2? Reply with one digit."), 17, 32)
    print("Arithmetic check", repr(arithmetic["text"]), flush=True)
    out.mkdir()
    records = []
    with (out / "responses.jsonl").open("xb") as handle:
        for n, row, seed in cases:
            for name in sorted(versions, key=lambda s: key(314159, "order", n, s)):
                user = user_message(row)
                prior = old[n, name]
                if prior["seed"] != seed or prior["input_digest"] != key(ids(user, versions[name])):
                    raise ValueError("input or seed mismatch")
                short = ids(user + "\n" + REQUEST, versions[name])
                result = generate(model, tokenizer, short, seed, POLICY["max_tokens"])
                result.update(case=n, condition=name, original_finish=prior["finish"])
                records.append(result)
                handle.write(encode(result))
                handle.flush()
    summary = {
        "host": host, "end_utc": datetime.now(timezone.utc).isoformat(),
        "arithmetic": arithmetic, "request": REQUEST, "post_hoc": True,
        "original": checksum(RUN / "responses.jsonl"), "new": checksum(out / "responses.jsonl"),
        "counts": {name: dict(Counter(r[name] for r in records))
                   for name in ("finish", "original_finish")},
        "within_50_whitespace_words": sum(0 < len(r["text"].split()) <= 50 for r in records),
        "empty": sum(not r["text"].strip() for r in records),
    }
    (out / "summary.json").write_bytes(encode(summary))
    print(summary["counts"], summary["within_50_whitespace_words"], "within word target")


if __name__ == "__main__":
    main()
