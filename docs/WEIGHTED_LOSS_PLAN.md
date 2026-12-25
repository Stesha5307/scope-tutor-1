# Synthetic verification of example weights

Use only invented messages, the existing local tokenizer with the
provisional Connect prompt, and deterministic scores over a compact
vocabulary. No dataset reader, checkpoint weights, optimizer or parameter
updates. Check the [Group proposal and uniform Turn reference](BALANCE_FINDINGS.md)
before considering either in a training loop.

## When eight does not divide the number of replies

The local MLX-LM 0.32.2 trainer at
`mlx_lm/tuner/trainer.py` divides accumulated gradients by a fixed count
and updates at multiples of that count. Ending between multiples leaves
some gradients unapplied. A separate short update normalized by its own
size would also distort a simple average across updates.

For this test only, split one complete pass of `N` eligible replies into
`W = ceil(N / 8)` windows, with sizes as equal as possible, larger windows
first. Use each reply exactly once. Never pad a window with duplicate
replies. For instance, distribute nine examples as five and four.

If reply `i` has global weight `pᵢ` and teacher-token mean loss `Lᵢ`,
add `W × pᵢ × Lᵢ` to its window. Sum the gradients within each window.
**No second division** by eight, the window size or its weight total.
Averaging the window sums over the pass recovers `Σ pᵢ Lᵢ` at fixed
parameters. For equal windows of eight, this reduces to the earlier
`N × pᵢ` multiplier followed by division by eight. Compare with a single
padded batch containing the full pass.

This is a candidate for a custom loop. The stock loop would introduce
an additional division and uses different update boundaries. An AdamW
trajectory can change with order and window sizes even when the overall
fixed-parameter calculation is exact.

## Cases and pass conditions

- Use invented problem groups with 3 and 5 teacher turns, then add a
  one-turn group for 9, or another five-turn group and a one-turn group
  for 14. These cover exact division and the remainders of 8,985 and
  3,102 at eight per update. Include unequal target lengths, a one-token
  reply, repeated text, Unicode, previous teacher turns and right padding.
- Test original order and a permutation based on pilot seed 41. Reject
  any duplicate or missing index and any mismatched turn-to-weight binding.
  Derive expected weights directly from the fixture group sizes. Require
  positive weights summing exactly to one and no dropped examples.
- Compare MLX loss and every gradient with respect to padded scores against
  a Python calculation using the known teacher spans, independent of the
  mask. Require exactly zero gradient at every excluded position and a
  negative derivative for each teacher target's correct class.
- Differentiate through a common additive vector of class scores. Sum the
  one-example contributions and compare each window and the full-pass
  average with the independent scalar and vector references. Require
  finite results and maximum absolute error at most `1e-5` throughout.
  Verify that the Turn reference agrees with the existing unweighted loss.
  Demonstrate that a naive equal average of an eight-example mean and a
  singleton mean fails on an unequal synthetic case.
- Record the device, package versions, source digests, shuffle seed,
  fixture counts and numerical errors. Repeat locally. These checks
  establish how teacher content contributes to a fixed objective. They
  cannot establish optimizer behavior, tutoring quality or training memory.
