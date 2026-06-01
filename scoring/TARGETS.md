# Targets

Optimize `relative_output_mse` on the Qwen2.5-1.5B layer reconstruction
experiments:

- `qwen25_15b_layer_reconstruction_q_proj`
- `qwen25_15b_layer_reconstruction_k_proj`
- `qwen25_15b_layer_reconstruction_v_proj`
- `qwen25_15b_layer_reconstruction_o_proj`
- `qwen25_15b_layer_reconstruction_gate_proj`
- `qwen25_15b_layer_reconstruction_up_proj`
- `qwen25_15b_layer_reconstruction_down_proj`

Methods must also report and satisfy the compression constraints in
`scores.json`: about 50% sparsity, 4-bit weights, and the resulting compression
factor.
