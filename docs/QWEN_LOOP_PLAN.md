# Guarded transformer rehearsal

This is a software integration test. Keep the 4B checkpoint, MathDial,
raters, frozen-prompt decision and pilot authorization outside it. Use a
two-layer Qwen3 architecture initialized locally with random weights and
the existing verified tokenizer. Never accept a dataset, model location
or training switch in the rehearsal command.

## Before running

- Seed 41, context 512, hidden width 128, intermediate width 256, two
  query heads and one key/value head of dimension 64, tied embeddings,
  vocabulary 512. Remap only the token IDs used by the invented examples
  and padding, one-to-one. Use affine 4-bit quantization in groups of 64.
- Use 32 invented conversations with distinct synthetic IDs, half first
  replies and half later replies, increasing in example length. Keep
  the provisional Connect prompt and short request. Preserve all prior
  text and supervise only the final teacher content.
- Use the [four-update schedule](RESOURCE_PILOT_PLAN.md) with rank 8
  adapters on query and value projections of both blocks. Expect 8
  trainable tensors, 7,168 values and 54 frozen tensors. Retain separate
  fixed checks of 32, 655,360 and 904 for the future full model.
  Set `MLX_ENABLE_TF32=0` before MLX import, use the earlier explicit
  AdamW settings and exercise activation checkpointing in one process.
- Simulate host readings for the small fixture only, and report actual
  Metal peak and host memory separately. The 10 GiB entry target for
  real Qwen training is unchanged. Use the real MLX peak counter for
  the test. Do not change OS memory limits.

## Required evidence

Check the exact adapter names and shapes. Verify the frozen tensor bytes
and quantization configuration before and after updates and on reload.
Reject any missing or extra supervised positions, step order mismatch,
nonfinite value or partial update. Check that exactly four updates occur
at 8, 16, 24 and 32 contributions, and that the adapter changes.

After the fourth update, serialize the adapter alone to a temporary
directory. Release the original model, gradients and optimizer. Recreate
the same synthetic base from the seed and reload the adapter. Require
identical adapter contents and a maximum absolute score difference of
1e-5 or less on a fixed prefix. Restore the original layer method after
activation checkpointing, including on failure.

In a separate test, inject a critical pressure reading after example 12.
Require one completed update, zero checkpoint saves and disposal of all
pending gradients. Retain the trace and progress counts. Report actual
failures separately from the expected stop. Repeat and compare numerical
digests. This test cannot measure Qwen3-4B memory requirements or teaching
quality.
