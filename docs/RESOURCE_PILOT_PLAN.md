# Four-update resource pilot protocol v1

**Preparation only.** No command here may start Qwen optimization.
The [study](../configs/study.toml) still has training disabled. The
prompt, training policy and permission to update real model weights
remain open. Leave validation, the sealed test and human ratings alone.

## Workload before observing results

This run would measure feasibility on the Mac. Never select a checkpoint
or rank prompts using this workload.

1. Verify the locked training receipt, Connect batch ledger and tokenizer.
   Use only original complete training examples at 512 tokens with the
   provisional Connect prompt and short practice request. Rebuild the
   workload and check teacher masks again with frozen B before a real run.
2. Sort all eligible replies by sequence length. Break ties by hashing
   seed 41, `resource-pilot`, group, record and depth. Target the 32 ranks
   `floor(j × (N − 1) / 31)` for `j` from 0 through 31. Starting at the
   longest end, take the nearest unused problem group, breaking ties
   toward a higher rank. Present the chosen replies shortest to longest.
   Count any substitutions. This deliberately includes long examples.
   The timing will mix length, warm-up and order effects.
3. Re-render all 32 with the pinned template. Verify exact complete
   lengths and decoded teacher targets. Keep IDs, prompts, history and
   earlier replies out of the scored tokens. Use one example per
   microstep. Average each reply's teacher loss and give it coefficient
   1/8. Sum eight contributions once per update. Stop at four updates.
   This resource sample has one reply per group. The eventual study's
   full-data weighting is a separate decision.
4. For a later authorized run, verify the local 4-bit snapshot, require
   usable Metal, enable activation checkpointing in an isolated process
   and record dtypes. Propose `MLX_ENABLE_TF32=0` before MLX import,
   following the [simulation](TOY_UPDATES.md). Confirm the actual
   numerics before fixing any comparison. Keep rank 8, scale 2, no
   dropout and the last eight layers' query and value projections.
   Use AdamW, learning rate 0.00005, betas 0.9 and 0.999, epsilon 1e-8,
   zero weight decay and no bias correction. Use a dedicated loop.
   Never change the system wired-memory limit.

## Proposed safety checks

- Immediately before loading, collect three fresh readings about two
  seconds apart. Require at least 10 GiB estimated available and normal
  pressure in every reading, with no two consecutive swap increases.
  Reject missing, duplicate, stale or impossible readings. Never use an
  archived report to authorize a run.
- Inspect the host after loading, before and after each synchronized
  microstep, immediately before and after each update and around final
  verification. Reject unknown or critical pressure immediately. On a
  warning, pause and sample again after two seconds. A second warning
  stops the run. Stop on two consecutive swap increases, missing
  telemetry or MLX peak above 12 GiB. The available-memory target is
  for entry. Allocating the model consumes some of that headroom.
- [Apple's memory-pressure handler](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_memorystatus_notify.c)
  reports the [dispatch flags](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/event_private.h)
  for normal (1), warning (2) and critical (4). Preserve the raw codes.
  The [MLX memory limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html)
  is advisory. Sampling cannot interrupt a kernel already running or
  guarantee that a sudden allocation will fit.
- Reject non-finite losses, gradients, adapter values or AdamW moments,
  incorrect target counts or update indices and any frozen-weight change.
  Abandon partial windows on failure. Never retry or select an aborted
  adapter. Keep the event trace, failure reason and progress counts.
- Require 32 trainable tensors comprising 655,360 values. Verify the
  904 frozen tensors against the initial state, including quantization
  metadata, without keeping a second Qwen copy in memory. Require a
  changed adapter and exactly four completed updates. Release the first
  model before reload and require maximum absolute difference at most
  1e-5 on fixed-input logits using identical precision settings. Record
  synchronized wall time, token counts, throughput, swap and pressure,
  MLX peak and process RSS separately. A passing pilot would still
  leave the 1,024-token budget unverified.

The preparation check will use invented operations and readings to
exercise the stop decisions. A simulated pass counts as zero Qwen updates.
