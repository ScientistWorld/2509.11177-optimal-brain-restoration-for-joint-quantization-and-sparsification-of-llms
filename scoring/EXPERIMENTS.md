# Experiments

`qwen25_15b_layer_reconstruction_q_proj`,
`qwen25_15b_layer_reconstruction_k_proj`,
`qwen25_15b_layer_reconstruction_v_proj`, and
`qwen25_15b_layer_reconstruction_o_proj` measure whether Hadamard-rotated
compressed attention projection slices preserve held-out layer outputs better
than direct pruning plus quantization at the same compression level.

`qwen25_15b_layer_reconstruction_gate_proj`,
`qwen25_15b_layer_reconstruction_up_proj`, and
`qwen25_15b_layer_reconstruction_down_proj` repeat the same rotated test on MLP
projection slices, giving future agents a second layer family to optimize
against.

All experiments are scored from compressed tensor artifacts, not by rerunning a
method inside the evaluator and not by trusting method-reported metric values.

The completed seven-layer run supports the benchmark: at W4 and 50% sparsity,
`obr_rtn` improved relative output MSE on every target slice. Averaged across
the seven experiments, relative output MSE dropped from 0.0787 to 0.0264 while
the Hessian objective dropped from 0.1018 to 0.0163, preserving the compression
constraints.

The finalized train/test split keeps the same problem distribution while using
independent activation samples. On the visible train slice, mean relative output
MSE is 0.0790 for `naive_wanda_rtn` and 0.0265 for `obr_rtn`; on the held-out
test slice, it is 0.0791 and 0.0264. The close train/test agreement is the
baseline signal future improve-mode agents should preserve while reducing the
reconstruction errors.
