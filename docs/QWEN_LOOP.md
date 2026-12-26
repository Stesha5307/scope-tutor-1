# Guarded Qwen3 rehearsal

**A disposable two-layer transformer completed four updates.** The
[driver](../training/qwen_driver.py) now connects the resource controller
to MLX-LM's Qwen3 architecture, teacher-only loss, activation checkpointing,
AdamW and adapter reload. It also stopped when the test injected a critical
memory warning. Qwen3-4B remains unchanged.

These results come from one GPU invocation on the M5 Pro. The planned
second invocation was declined, so reproducibility across fresh launches
remains unverified. The interrupted and uninterrupted cases in the first
invocation agreed exactly on the contributions from the first 12 replies.

## What was measured

The [protocol](QWEN_LOOP_PLAN.md) used seed 41 and local random 4-bit
weights. The [invented examples](../scripts/pilot_fixtures.py) consist of
16 openings, eight second replies and eight third replies. The local
tokenizer rendered them with the provisional Connect prompt. A reversible
ID map kept the vocabulary small. The examples contained 7,140 tokens,
including 318 scored teacher tokens. Each input was 197–261 tokens long.

| Case | Completed examples | Updates after examples | Saved adapter | Pending gradients after cleanup |
| --- | ---: | --- | --- | --- |
| Injected critical pressure | 12 | 8 | No | None |
| Uninterrupted | 32 | 8, 16, 24, 32 | Temporary | None |

The driver verified all eight trainable matrices and 7,168 adjustable
values. The two blocks used rank-8 adapters on the query and value
projections. The 54 frozen tensors and quantization settings matched the
initial state. The full model has its own required layout of 32 trainable
tensors, 655,360 values and 904 frozen tensors. Tests reject either
layout supplied to the other model's controller.

After the fourth update the driver saved only the adapter, released the
original transformer and constructed a fresh base from the same seed.
The adapter contents matched exactly after reload. The maximum difference
in the final scores for the fixed probe was zero, within the 1e-5 limit.
Temporary files were discarded. The driver restored the original layer
method after each case so gradient checkpointing did not remain active.

## What this means for the 4B pilot

The pressure readings in the rehearsal were simulated. Actual MLX
allocations peaked at 28.20 MiB in the small test process. The host's
available-memory estimate at startup was 6.41 GiB. These figures cannot
predict how much memory the full model will need. The [live entry
check](RESOURCE_PILOT.md#host-readings) for the 4B model remains separate.

The generic driver accepts a fresh-model factory and validated batches.
This rehearsal used the two-layer random model and invented inputs.
The later [4B launcher](ADAPTER_TRIAL.md) has passed input checks only.
A future authorized run needs a verified local factory, frozen prompt,
rechecked training batches, live host measurements, a persistent failure
log and a decision about full-model training settings. The review remains
paused and the test split stays sealed.

## Local verification

The offline suite uses synthetic inputs and no GPU.

```sh
.venv/bin/python -m unittest discover -s tests -q
```

The [fixture command](../scripts/check_qwen_loop.py) is
`.venv/bin/python -m scripts.check_qwen_loop`. It requires a fresh
process with Metal access, the existing local tokenizer and the short
practice template audit. It accepts no model or dataset path. The command
sets `MLX_ENABLE_TF32=0` locally and writes a private record under
`results/phase4/qwen-loop/`. The record separates actual host and peak
measurements from simulated pressure events. Compare `checks_digest`
for numerical reproduction separately from timing and resource usage.
