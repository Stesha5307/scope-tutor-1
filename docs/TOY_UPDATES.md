# Four optimizer steps on one synthetic layer

**The optimizer and restart checks passed twice with full float32 matrix
calculations.** The default precision setting failed on the first step.
The final code reproduced that failure when we switched back to the
default. We kept the original numerical thresholds throughout.

The rehearsal used invented messages and a fixed table of random token
features. A single 4-bit layer predicted a token using only the preceding
token. The test exercised the actual MLX-LM LoRA layer and MLX AdamW
optimizer. It used the local Qwen tokenizer and no Qwen weights or MathDial
records. It cannot tell us whether fine-tuning improves a tutor.

## What changed during the check

Each case started from the same frozen 64-by-256 projection with one
rank-8 adapter. The adapter contains 2,560 adjustable values in two
matrices. The first matrix stayed fixed at step one, as expected when
the second matrix starts at zero. Both had changed by step four.
The packed base weights, quantization scales, offsets and fixed token
features stayed identical.

We compared [two weighting rules](BALANCE_FINDINGS.md) in each of two
schedules. With eight teacher replies we used four complete passes. With
nine replies we used two passes, distributing each pass into five replies
and four replies. This checks the treatment of a partial update. The
[protocol](TOY_UPDATE_PLAN.md) defines the seed, learning rate, AdamW
options and bounds.

The [independent calculation](../scripts/toy_reference.py) used NumPy
float64 and explicit teacher positions, with no MLX mask or automatic
differentiation. It started from the same dequantized base and initial
adapter. Its gradient, moments and adapter were carried forward independently.
Unit tests checked its derivatives against finite differences.

## Maximum absolute differences over four updates

| Rule | Replies per update | Loss | Gradients | Adapter values | AdamW moments |
| --- | --- | ---: | ---: | ---: | ---: |
| Equal reply | 8, 8, 8, 8 | 2.06e-7 | 4.13e-9 | 3.73e-8 | 8.20e-10 |
| Equal problem group | 8, 8, 8, 8 | 1.79e-7 | 6.97e-9 | 3.79e-8 | 1.28e-9 |
| Equal reply | 5, 4, 5, 4 | 5.68e-7 | 1.02e-8 | 1.14e-8 | 1.08e-9 |
| Equal problem group | 5, 4, 5, 4 | 4.97e-7 | 3.59e-8 | 9.17e-9 | 6.02e-9 |
| Acceptance limit | All cases | 1e-5 | 1e-5 | 1e-6 | 1e-6 |

After update two, the check saved the two matrices and optimizer state
to temporary safetensors files. It built a fresh layer, reloaded the
files and continued updates three and four. The resumed branch and
uninterrupted branch agreed exactly on the adapter, optimizer state and
fixed-input scores. Reloading only the final adapter into a fresh layer
also reproduced the scores exactly. Temporary files were discarded.

This checks a restart from a known boundary in the same process. The
experiment regenerated a deterministic base and reused a known schedule.
A real restart must also restore the run configuration, data position,
shuffle and random state. The toy check does not test interrupted writes,
checkpoint selection, long runs or a transformer with many layers.

## Why the first attempt failed

Before the first update, the frozen GPU projection differed from the
float64 calculation by up to 2.666e-4. This happened for both the 4-bit
projection and a dense MLX multiplication using its dequantized weights.
Using the GPU projection as input to the independent loss calculation
reduced the first-step loss gap from 2.284e-5 to 5.80e-8. This isolated
the discrepancy upstream of the loss weighting.

The [MLX 0.33.0 precision guide](https://ml-explore.github.io/mlx/build/html/usage/precision.html)
explains how matrix operations on float32 arrays can use reduced
precision. After recording the failure, we set `MLX_ENABLE_TF32=0`
before importing MLX in the rehearsal process. The maximum frozen
projection error fell to 8.532e-8. Repeating the default setting
reproduced the original 2.284e-5 loss gap. This correction is local to
the check. No global setting or earlier pilot run was changed.

For the future comparison, explicitly record precision settings in
each run and keep them consistent across arms. Verify the actual model's
numerics and resource use before choosing a setting. This small float32
result does not establish a problem with previous Qwen generations.

## Local reproduction

Use the existing environment, local tokenizer and template audit. The
optimizer check needs Metal access. It does not accept a checkpoint or
dataset path. The second command runs the successful check.

```sh
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m scripts.check_toy_updates
```

For the original control, run
`.venv/bin/python -m scripts.check_toy_updates --default-precision`.
On the tested M5 Pro this intentionally leaves the MLX precision setting
unset and exits with the first tolerance failure. Other hardware may
behave differently. The [script](../scripts/check_toy_updates.py) records
successful runs under `results/phase4/toy-updates/`. Both full-precision
runs produced the same numerical digest. Their starting estimates of
available memory were 6.92 and 6.89 GiB, below the [proposed 10 GiB
target](ENVIRONMENT.md#first-pilot-budget) for a separate Qwen pilot.
The simulation's small memory footprint cannot predict training demand.
