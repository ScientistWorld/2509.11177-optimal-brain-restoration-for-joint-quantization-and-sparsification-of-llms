# Evaluation

The primary metric is `relative_output_mse`, the held-out layer-output mean
squared error of the compressed weight matrix divided by the original layer
output energy. Lower is better.

Secondary benefit metric:

- `hessian_objective`: the row-wise second-order perturbation objective induced
  by the calibration activation Hessian. Lower is better.

Constraint metrics:

- `sparsity_pct`: measured fraction of zero weights. The target is 50%.
- `weight_bits`: signed weight quantization bit width. The target is 4.
- `compression_factor`: dense FP16 storage divided by sparse low-bit storage,
  ignoring sparse-index overhead. Higher is better.

The evaluator reads `outputs/obr_layer_benchmark/artifact.json` plus the
referenced compressed-weight tensor file, reconstructs the same deterministic
Hadamard-rotated layer benchmark from method-independent metadata, recomputes
all metrics, and writes `scoring/scores.json`. It does not import from
`method/`.
