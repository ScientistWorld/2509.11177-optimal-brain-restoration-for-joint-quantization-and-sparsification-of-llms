# Targets

Lower held-out reconstruction error on all seven experiments, at the fixed
operating point:

- `qwen25_15b_layer_reconstruction_q_proj`
- `qwen25_15b_layer_reconstruction_k_proj`
- `qwen25_15b_layer_reconstruction_v_proj`
- `qwen25_15b_layer_reconstruction_o_proj`
- `qwen25_15b_layer_reconstruction_gate_proj`
- `qwen25_15b_layer_reconstruction_up_proj`
- `qwen25_15b_layer_reconstruction_down_proj`

Ranked metrics per experiment (all lower is better): `relative_output_mse`
(coefficient 1.0, primary), `relative_output_mse_p95` (0.35),
`hessian_objective` (0.5). The rank is the weighted sum of improvements over the
reference `obr_rtn` (each experiment has weight 1/7).

Constraint metric: `sparsity_pct` is measured and must be at least 50%. Each
row must also lie on a uniform grid of at most 16 levels including zero
(4-bit). Both are hard gates checked by the evaluator from the tensors, and
neither is rewarded. A gate failure, a missing experiment or a malformed tensor
scores that experiment as an all-zero layer. Passing tensors are scored after
projection onto their validated grid.

Reference (hidden test, seven-layer mean): `relative_output_mse` 0.01580 vs
0.07900 for the fixed baseline (train: 0.01580).
