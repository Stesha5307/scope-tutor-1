# Scope Tutor-1

HQScope is testing whether fine-tuning Qwen3-4B on MathDial improves the next
tutor response to a student working on a held-out math problem. This is a local
research project independent of Polya.

**Phase 1 complete.** The Mac passed an MLX Metal check and an offline generation
test with tiny random weights. No MathDial files or pretrained weights have been
downloaded. No model has been trained or evaluated for tutoring quality.

| Arm | Shared 4-bit Qwen3-4B | Specialized system prompt |
| --- | --- | --- |
| A | Unmodified | Absent |
| B | Unmodified | Frozen |
| C | QLoRA adapter | Same frozen prompt |
| D | Same adapter as C | Absent |

The main comparison is **C minus B**. A and D help identify how much each
model relies on the prompt. The [research plan](RESEARCH_PLAN.md) defines what
“unseen” means and how to handle overlap in MathDial.

## Reproduce Phase 1

From the repository root on an Apple silicon Mac with macOS 15 or newer, use
the existing `.venv` or bootstrap a clean checkout with the commands below.
The bootstrap needs network access for packages and Python only. It keeps uv,
its cache and the managed interpreter under `.tools/`.

```sh
python3 -m pip install --disable-pip-version-check --no-cache-dir \
  --target .tools --only-binary=:all: uv==0.14.0
UV_PYTHON_INSTALL_DIR="$PWD/.tools/python" UV_CACHE_DIR="$PWD/.tools/cache" \
  .tools/bin/uv sync --locked --managed-python
```

Run the following checks offline. The last two need a session with Metal access.
Both fail if the GPU is unavailable.

```sh
.tools/bin/uv pip check --offline --cache-dir .tools/cache --python .venv/bin/python
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_gpu.py
.venv/bin/python -m scripts.smoke_test
```

The smoke test creates a temporary two-layer Qwen3 model and a synthetic
tokenizer, quantizes, saves, reloads and generates up to eight tokens. Check for
`"kind": "random-fixture"` and finite token probabilities. The text has no
research meaning. For a later approved local conversion, the same command accepts
`--model-dir /absolute/path/to/local/conversion`. It accepts no remote model ID.
Shape checks alone cannot authenticate the source revision.

## Navigate the study

- [Draft settings](configs/study.toml) specify source revisions, arms, seeds and
  the disabled pilot. This file is a design record, separate from MLX-LM CLI input.
- [Machine and software](docs/ENVIRONMENT.md) explain the memory budget and limits.
- [Sources and licensing](docs/SOURCES.md) record the upstream evidence and obligations.
- [Training](training/README.md), [prompt selection](prompts/README.md) and
  [evaluation](evaluation/README.md) describe the proposed protocol.
- [Journal](LOG.md) records observations in time order. Use the
  [run record](docs/RUN_RECORD.md) for each later experiment.
- [Working rules](AGENTS.md) cover isolation, access and reproducibility.

Local-only directories hold raw inputs in `data/raw/`, derived examples in
`data/processed/`, manifests and the sealed holdout in `data/splits/`, adapters
in `checkpoints/` and per-run outputs in `results/`. Keep approved summaries in
the journal. Do not put test files beside MLX-LM training files.

**Next milestone** — implement grouping and leakage checks using synthetic
fixtures, then acquire only the pinned MathDial training file in Phase 2.
