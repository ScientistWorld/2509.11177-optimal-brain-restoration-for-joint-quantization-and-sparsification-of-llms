# Experiments

`qwen25_15b_layer_reconstruction_q_proj` measures whether a compressed
attention projection preserves held-out layer outputs better than direct
pruning plus quantization at the same compression level.

`qwen25_15b_layer_reconstruction_gate_proj` repeats the same test on an MLP
projection, giving future agents a second layer type to optimize against.

Both experiments are scored from method artifacts, not by rerunning a method
inside the evaluator.
