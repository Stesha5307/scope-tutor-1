"""Run the 96 previously verified synthetic submissions locally, once."""

import json
import os

from scripts import prepare_pairs as inputs
from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, checksum
from scripts.mathdial import digest, key
from scripts.prompt_inputs import PILOT
from scripts.run_prompt_pilot import run
from scripts.short_study import render_ids
from scripts.step_check import conditions

OUT = inputs.OUT
PREVIEW = OUT / "input-audit.json"
PREVIEW_SHA = "18ea6013913df0f0ce05b4782378ada831e1edb08d59cf5ef560ebd43465dda9"
AUDIT = OUT / "run-audit.json"
RUN = OUT / "run"


def design():
    if checksum(PREVIEW) != PREVIEW_SHA:
        raise ValueError("changed arithmetic preview")
    prior = json.loads(PREVIEW.read_bytes())
    protocol = prior["protocol"]
    for name, sha in protocol["sources"].items():
        if checksum(ROOT / name) != sha:
            raise ValueError(f"changed preview source {name}")
    planned = inputs.planned()
    texts = {"plain": None, **conditions()}
    hashes = {k: digest(v.encode()) if v else None for k, v in texts.items()}
    if hashes != protocol["prompts"] or key(planned) != protocol["cases"]:
        raise ValueError("changed prompts or submissions")
    ordered = sorted(planned, key=lambda r: key(PILOT["seed"], "arithmetic-order", r[0]))
    protocol.update(preview_sha256=PREVIEW_SHA, order_seed=PILOT["seed"],
                    order_sha256=key(ordered), run_sources={p: checksum(ROOT / p) for p in (
                        "docs/ARITHMETIC_PAIRS.md", "scripts/run_pairs.py",
                        "scripts/run_prompt_pilot.py", "configs/prompt_pilot.toml",
                        "configs/qwen.lock.json", "uv.lock")})
    return prior, ordered, texts


def main():
    os.umask(0o077)
    if RUN.exists():
        raise FileExistsError("preserving previous run")
    audit, ordered, texts = design()
    save(AUDIT, audit)
    run(RUN, AUDIT, audit, ordered, texts, render_ids, show_results=False)


if __name__ == "__main__":
    main()
