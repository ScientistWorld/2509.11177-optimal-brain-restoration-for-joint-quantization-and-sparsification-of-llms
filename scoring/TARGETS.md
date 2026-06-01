# Targets

Optimize `relative_output_mse` on both layer reconstruction experiments:

- `qwen25_15b_layer_reconstruction_q_proj`
- `qwen25_15b_layer_reconstruction_gate_proj`

Methods must also report and satisfy the compression constraints in
`scores.json`: about 50% sparsity, 4-bit weights, and the resulting compression
factor.
