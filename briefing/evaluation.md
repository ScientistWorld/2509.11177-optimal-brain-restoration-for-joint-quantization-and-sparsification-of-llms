# Evaluation

## Submission interface

Write `outputs/<name>/artifact.json` (the reference uses
`outputs/layer_benchmark/`) plus a safetensors file in the same directory:

```json
{
  "weights_file": "compressed_weights.safetensors",
  "experiments": {
    "qwen25_15b_layer_reconstruction_q_proj": {
      "methods": {"my_method": {"weight_key": "q_proj.my_method.weight"}}
    }
  }
}
```

Each `weight_key` names a float32 192 x 512 tensor in the preprocessed basis.
The evaluators read only `weights_file` and the `weight_key` entries; any other
field (paths, shapes, seeds, bit widths, reported numbers) is ignored. Every
method found under `outputs/*/artifact.json` is scored. The comparison
baseline `naive_wanda_rtn` (activation-weighted magnitude pruning to 50% per
row, then per-row symmetric 4-bit round-to-nearest) is computed by the
evaluator itself; a submitted method with that name is ignored.

## Gates (operating point)

Per experiment and method, the evaluator checks: tensor present, shape
192 x 512, finite values, at least 50% exact zeros, and every row on a uniform
grid of at most 16 levels including zero (tolerance 1e-3 of a grid step, to
absorb float32 rounding). A tensor that passes is scored after projection onto
its validated grid: each value is replaced by `step_r * k`, where `step_r` is
the row's grid step (its smallest nonzero magnitude divided by the smallest
integer that puts the row on a grid) and `k` the nearest integer code. What is
scored is exactly what one per-row scale plus 4-bit codes can store; deviations
inside the tolerance carry no information. A method that fails any gate on an
experiment, or omits the experiment, is scored there at the failure floor: the
score of an all-zero layer (`relative_output_mse` = 1,
`relative_output_mse_p95` = 1, `hessian_objective` of the zero layer).
Reconstruction metrics of passing methods are also capped at this floor. The
source weights are verified by SHA-256; if they do not match, the evaluation
aborts.

## Metrics (per experiment, on 32,768 held-out activation probes)

- `relative_output_mse` (primary, lower is better): mean squared error of the
  compressed layer's outputs divided by the original layer's output energy.
- `relative_output_mse_p95` (lower is better): 95th percentile over output
  rows of the per-row relative output error.
- `hessian_objective` (lower is better): (1/rows) * sum_r dw_r H dw_r^T with
  `H = 2 E[x x^T] + 0.01 mean(diag) I` estimated on the held-out probes,
  where dw is the compressed-minus-original weight.
- `sparsity_pct`: measured percentage of zeros. Reported, gated at >= 50%, not
  ranked.

## Rank

`rank = sum_exp weight_exp * sum_metric |coefficient| * improvement`, where
improvement is the reduction relative to the reference for lower-is-better
metrics. Weights and coefficients are in `scoring/reference.json`: each of the
seven experiments has weight 1/7, and the coefficients are
`relative_output_mse` 1.0, `relative_output_mse_p95` 0.35,
`hessian_objective` 0.5 and `sparsity_pct` 0.

## Scripts

- `scripts/evaluate.sh` -> `scoring/scores.json` (visible probes, for
  development)
- `scripts/evaluate_train.sh` -> `scoring/scores_train.json` (same visible
  probes)
- `scripts/evaluate_test.sh` (no arguments) -> `scoring/scores_test.json`
  (hidden held-out probes). Any existing score file is deleted before scoring,
  and the script exits non-zero when no submitted method is found.

Train and test use independent probe draws of the same size from the same
distribution, both independent of the calibration set. The train probes are
fixed and stored as their second moment in
`eval/train/train_probe_statistics.safetensors`; the test probes exist only
inside the hidden evaluator. Failure reasons are listed under each
experiment's `failures` entry.
