# Qwen3-4B exploratory adapter trial

**One four-update trial completed on 2026-12-26.** Updates are disabled
again. See the [results and limitations](ADAPTER_FINDINGS.md).
The launcher connects the [Probe comparison plan](EXPLORATORY_COMPARISON.md)
to the local 4-bit model and the [guarded loop](QWEN_LOOP.md). It covers the small
training step only. It has no inference comparison, rater or test-set
access. The separate main study remains disabled.

## Reproduce the input check

From the prepared research workspace, run the following commands.

```sh
.venv/bin/python -m scripts.prepare_data --verify
.venv/bin/python -m scripts.adapter_trial
.venv/bin/python -m unittest discover -s tests -q
```

The [launcher](../scripts/adapter_trial.py) defaults to CPU verification.
It checks the original comparison receipt and its 18 pinned sources.
It streams checksums for all nine files in the local conversion and
compares the safetensors index with the header. It checks the packed
query and value matrices, scales and biases in the last eight layers
against the intended rank-8 adapter shapes. The 904 frozen tensors
include 253 packed unsigned 32-bit arrays and 651 bfloat16 arrays.
The intended adapter has 32 tensors with 655,360 values in total.
No weights are instantiated in the CPU check.

With the local tokenizer, reconstruct the 32 examples from the training
partition only. Keep the exact provisional Probe text and short request.
Compare lengths, order, input tokens and shifted teacher masks against
the original preview. The check reproduced 13,010 sequence tokens,
including 769 final teacher tokens. It needs the original private
preview and conversion receipts. It never downloads a missing artifact.

## Trial limits

The [trial setting](../configs/adapter_trial.toml) keeps updates off.
An explicitly authorized exploratory run would require both enabling
that setting and passing `--run` in a fresh process. Keep the original
[study settings](../configs/study.toml) unchanged. The provisional trial
cannot satisfy the main study's prompt freeze, review or checkpoint rules.
Never select this adapter for the main study.

Use seed 41, complete examples of at most 512 tokens, batch size one
and eight contributions per AdamW update. Give each teacher-reply mean
loss weight 1/8. Stop at four updates. Reuse the [optimizer, precision
and stop rules](RESOURCE_PILOT_PLAN.md). The present sample selects one
reply per training group by hash and uses Probe. The earlier resource
preview used length ranks and Connect. Keep their measurements separate.

The [local model factory](../training/adapter_trial.py) loads only the
verified directory with strict weight checks and remote code disabled.
It checks file identity before and after each load. The process checks
Metal and samples host memory three times before model loading. Each
sample must show at least 10 GiB available and normal pressure. Two
successive swap increases block entry. Abort on invalid telemetry,
critical pressure, sustained warnings, excessive swap growth or a
measured MLX peak above 12 GiB. These checks run between operations.
They cannot interrupt an allocation in progress.

## Evidence and failures

Each invocation that passes the configuration checks creates a private
UTC directory under `results/phase4/adapter-trial/`. Check `report.json`
for the outcome. The status `inputs_verified` covers CPU preparation
alone. It gives no evidence about speed, memory fit or teaching quality.

An actual run also writes `events.jsonl` with elapsed time, memory,
pressure, swap, step counts and update counts. Observations are flushed
immediately and synced after updates. The report includes the weighted
loss contributions and throughput from the first step through the last
update, including monitoring overhead. Abrupt process termination may
leave an incomplete trace. Treat any run without a completed report as
invalid.

The original base must be unchanged and the adapter must change. Release
the first model, recheck memory, reload the adapter on a fresh copy
and require exact adapter content and maximum logit error at most 1e-5.
After successful checks and cleanup the staged directory moves to
`checkpoints/probe-trial-<UTC>/`. It contains `adapters.safetensors`
and `adapter_config.json`. Require `verified_adapter` status and matching
file digests before using it. A stopped run is ineligible for comparison.

[Offline tests](../tests/test_adapter_trial.py) exercise the launcher
with disposable fixtures and simulated measurements, including a failed
reload and a last-minute memory stop. In the authorized 4B trial on
the Mac, the original weights stayed unchanged and the reloaded adapter
reproduced the verification logits exactly.
