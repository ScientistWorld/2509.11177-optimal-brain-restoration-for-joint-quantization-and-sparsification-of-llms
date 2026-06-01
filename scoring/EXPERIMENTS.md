# Experiments

`qwen25_15b_layer_reconstruction_q_proj`,
`qwen25_15b_layer_reconstruction_k_proj`,
`qwen25_15b_layer_reconstruction_v_proj`, and
`qwen25_15b_layer_reconstruction_o_proj` measure whether compressed attention
projection slices preserve held-out layer outputs better than direct pruning
plus quantization at the same compression level.

`qwen25_15b_layer_reconstruction_gate_proj`,
`qwen25_15b_layer_reconstruction_up_proj`, and
`qwen25_15b_layer_reconstruction_down_proj` repeat the same test on MLP
projection slices, giving future agents a second layer family to optimize
against.

All experiments are scored from method artifacts, not by rerunning a method
inside the evaluator.

The completed two-layer smoke run supports the benchmark: at W4 and 50%
sparsity, `obr_rtn` reduced relative output MSE from 0.0780 to 0.0237 on
`q_proj` and from 0.0800 to 0.0238 on `gate_proj`, while preserving the
compression constraints.
