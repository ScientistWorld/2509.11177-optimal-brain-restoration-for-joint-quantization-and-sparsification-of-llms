# Experiments

All seven experiments ask the same question on a different real weight matrix:
at a fixed compression operating point (4-bit weights on a per-row uniform
grid, at least 50% zeros), how well does the compressed linear layer preserve
its outputs on held-out activations, compared with a simple
prune-then-round baseline? Each experiment has weight 1/7.

- `qwen25_15b_layer_reconstruction_q_proj`, `..._k_proj`, `..._v_proj`,
  `..._o_proj`: attention projection slices of Qwen2.5-1.5B-Instruct layer 0.
- `qwen25_15b_layer_reconstruction_gate_proj`, `..._up_proj`,
  `..._down_proj`: MLP projection slices of the same layer, a second layer
  family with different weight statistics.

Each experiment reports the mean relative output error (primary), its 95th
percentile over output rows (so error cannot hide in a few rows), the
second-order layer loss on held-out activations, and the measured sparsity.
Sparsity is a gate, not a reward: compression cannot be traded for accuracy,
and a run that breaks the operating point scores as an all-zero layer on that
experiment. Tensors are scored as stored in 4 bits: after projection onto their
validated per-row grid. Every method works from the same fixed calibration
statistic, and the held-out activations are never available to it.

Reference results on the hidden test (mean over the seven layers):

| method | relative_output_mse | p95 | hessian_objective | sparsity % |
|---|---:|---:|---:|---:|
| `naive_wanda_rtn` (fixed baseline, computed by the evaluator) | 0.07900 | 0.1323 | 0.1034 | 50.00 |
| `obr_rtn` (reference) | 0.01580 | 0.0247 | 0.0217 | 50.04 |

The reference improves on the baseline on every layer, and the visible train
split agrees with the hidden test to four decimals (0.01580 on both). The
reference is not at a bound of any ranked metric: an error-free layer would
rank about +0.035 above it, and better reconstructions at the same operating
point are known to exist (a variant reaching 0.0120 mean error, rank +0.0086,
was run during hardening). Redrawing the calibration set moves the reference
by at most 0.00025 rank.
