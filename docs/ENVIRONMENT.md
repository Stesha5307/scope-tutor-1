# Phase 1 environment

Measured on 2026-12-25. Host identifiers and serial numbers are omitted.

| Resource | Observation |
| --- | --- |
| Host | MacBook Pro Mac17,9, Apple M5 Pro, native arm64 |
| CPU and GPU | 15 CPU cores, 16 GPU cores, Metal supported |
| OS | macOS 26.6, build 25G72 |
| Unified memory | 24 GiB installed, about 5.10 GiB estimated available at 00:11 UTC |
| Metal recommended working set | 17.76 GiB, shared with the rest of the system |
| Free space on workspace volume | About 615 GiB initially and 613 GiB at the GPU check |
| System Python | Xcode Python 3.9.6, unchanged |
| Local runtime | uv 0.14.0, CPython 3.12.16 arm64, Git 2.54.0 |
| ML stack | mlx 0.33.0, mlx-metal 0.33.0, mlx-lm 0.32.2, transformers 5.27.1 |

The [MLX installation guide](https://ml-explore.github.io/mlx/build/html/install.html)
specifies native Python 3.11+ and lists macOS 15+ for current Apple silicon
installs. The [MLX-LM release](https://pypi.org/project/mlx-lm/0.32.2/)
also requires Python 3.11+. Its installed metadata requires MLX ≥0.32.2 on
Darwin and Transformers ≥5.7. The Mac used the matching macOS 26 arm64 Metal
wheel. [MLX 0.33.0](https://pypi.org/project/mlx/0.33.0/) and the other wheels
are pinned with hashes in [uv.lock](../uv.lock). No CUDA or PyTorch stack is needed
for this path. Phase 1 uses local files and the standard library test runner.

## Reading memory measurements

`scripts/check_gpu.py` reports bytes. Divide by 2³⁰ for GiB. The available
estimate comes from `psutil.virtual_memory()` and varies with other processes.
The Metal working-set recommendation is neither reserved nor currently free.
The sandbox blocked direct swap statistics. In a native macOS session,
run `.venv/bin/python -m scripts.check_headroom` for three read-only
observations two seconds apart. The [script](../scripts/check_headroom.py)
records the raw kernel pressure code, available memory and swap use
under `results/phase4/headroom/`. Confirm pressure in Activity Monitor.
Record fresh readings before, during and after a future pilot.

On 2026-12-25 at 07:45 UTC, after the [synthetic checks](WEIGHTED_LOSS.md),
the available estimate ranged from 3.74 to 4.04 GiB. Swap use rose from
15.21 to 15.28 GiB, then held steady. The raw pressure code was 2 at all
three observations. These are system-wide readings over four seconds.
They cannot attribute memory use to a particular process or predict a
training peak. The available estimate was below the proposed pilot target.

The sandbox also hid the GPU. Both GPU scripts passed in a native session
with device access. A failed Metal import in a restricted session warrants
checking permissions before changing the software stack. The GPU check sends
a matrix product to `mx.gpu` explicitly, forces evaluation, synchronizes and
compares the full result to known values.

## First pilot budget

The [pilot preview](RESOURCE_PILOT.md) includes updated Mac readings
and verified example lengths. Run `.venv/bin/python -m scripts.pilot_readiness`
in a native session for a fresh entry check. It cannot start a model.

Use the [proposed pilot](../configs/study.toml) only after the data, template and
mask checks in the roadmap. Four billion weights at four bits need about
1.86 GiB for the packed values alone. Scales, biases, other tensors, activations,
the large vocabulary logits, optimizer and Metal allocations add to this.
Conversion from the [8.06 GB original snapshot](https://huggingface.co/Qwen/Qwen3-4B/tree/main)
had its own transient memory cost. Reuse the verified conversion. The
[earlier forward check](TEACHER_TARGETS.md#numerical-checks-on-the-mac)
did not measure training memory.

Aim for **at least 10 GiB available** and green memory pressure before a pilot.
Close heavy workloads first. Monitor conversion separately. Begin at 512 tokens,
one example at a time with activation checkpointing, accumulating eight
microbatches per update. Limit the first pilot to 32 microsteps (four updates).
Stop on non-finite loss, rising swap over successive readings, sustained yellow
or red memory pressure, or MLX peak above 12 GiB. These are conservative planning
thresholds. They do not guarantee a fit. Record peak MLX bytes and process RSS
separately because allocations can overlap.

If constrained, try four adapted layers and shorter **complete** examples.
Log changed coverage by problem and dialogue depth. If stable, profile 1,024
tokens on development data only when the length audit shows a coverage benefit.
Never increase system wired-memory limits for this study.
