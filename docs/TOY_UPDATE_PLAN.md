# Optimizer rehearsal on a synthetic layer

The [previous check](WEIGHTED_LOSS.md) held the scores fixed. This
rehearsal tests whether four actual optimizer steps preserve the intended
weights and can be resumed. It uses only invented chats, the pinned local
tokenizer, Connect and a single disposable layer. Do not open MathDial
records or Qwen weights. Keep the pilot and human reviews on hold.

## Fixed setup

- Use MLX on Metal and MLX-LM's LoRA linear wrapper. Make a 64-input,
  256-output affine 4-bit projection with group size 64 and no output
  bias. Freeze its packed weights, scales and offsets. Use fixed synthetic
  token features, rank 8, scale 2 and dropout 0. Seed the simulation with
  41. This layer predicts from only the preceding token. It has no
  attention, conversation memory or ability to demonstrate tutoring.
- Use the earlier synthetic messages. Remap token IDs one-to-one into
  the 256 classes. Keep the full chat for the MLX computation. Score only
  the final teacher content, using the verified shifted mask and one
  example per microstep.
- Compare equal weight per reply and equal weight per problem group.
  First use four passes of eight replies, in groups of three and five.
  Then use two passes of nine, adding a one-reply group. Shuffle with
  seed 41 plus the zero-based pass number. The expected update sizes are
  8/8/8/8 and 5/4/5/4. Sum each [window](WEIGHTED_LOSS_PLAN.md)
  without further normalization.
- Use AdamW with learning rate 0.00005, decay 0, beta values 0.9 and
  0.999, epsilon 1e-8 and bias correction disabled. This explicitly
  matches the installed MLX default for bias correction. Keep this
  choice provisional for future experiments.

## Verification criteria

1. Start from a zero-output adapter. Require exactly two trainable
   matrices and exact preservation of all frozen tensors after each
   update. Only the second matrix should move on step one because it
   starts at zero. Both must change by the end. Reject non-finite values.
2. Run a separate NumPy float64 trajectory from the same starting
   matrices and dequantized base. Use the known final teacher spans and
   group sizes to derive targets and weights independently. Compare
   window losses, both analytic gradients, AdamW moments and updated
   matrices on every step. Maximum absolute error must be at most
   1e-5 for loss and gradients and 1e-6 for moments and matrices.
   Check the reference gradients by finite differences on a small case.
3. After step two, save only the synthetic adapter and optimizer tensors
   in a temporary private directory. Reconstruct the initial layer,
   reload the tensors, confirm the step counter and fixed-input scores,
   and continue steps three and four from that state. Compare against
   an uninterrupted run with the same schedule. Require exact tensor
   recovery at reload and maximum absolute difference at most 1e-6
   on scores, adapter and optimizer state after resuming. Check the
   final adapter separately in a fresh layer without optimizer state.
4. Repeat the rehearsal. Keep checksums, sizes, optimizer options,
   device information, errors and timings under ignored local results.
   Discard temporary synthetic checkpoints. No preference about actual
   teaching, safe training memory or Qwen convergence follows from this
   test. The actual model pilot remains a separate decision.

## Precision amendment after the first attempt

On 2026-12-25 the default Metal path failed the original first-step
loss bound. The error was already visible in the frozen projection.
Repeat in a fresh process with `MLX_ENABLE_TF32=0` before importing MLX,
following the [MLX 0.33.0 precision guide](https://ml-explore.github.io/mlx/build/html/usage/precision.html).
Keep the thresholds, examples, optimizer and architecture fixed. Compare
the quantized and dense frozen projections to the same float64 reference.
Retain the failing result and record the precision choice. This amendment
applies only to the synthetic check.
