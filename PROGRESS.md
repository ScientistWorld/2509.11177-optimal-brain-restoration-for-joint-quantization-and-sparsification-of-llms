# Progress

## What Works

- Paper analysis is complete enough to implement the core algorithm: WANDA mask, Hessian approximation, pruning compensation, quantization compensation, and final RTN quantization.
- Workspace scripts, briefing files, scoring files, and method/eval separation are in place.
- `python validate.py --reference-only` passes on the login node.
- Audit confirmed that `eval/` reads method artifacts and does not import from `method/`.
- The first container benchmark completed successfully and produced real `scores.json` values from method artifacts.

## Results

- Completed scaled Qwen2.5-1.5B layer reconstruction smoke benchmark at W4 and 50% sparsity.
- `qwen25_15b_layer_reconstruction_q_proj`: naive WANDA+RTN relative output MSE `0.07803`, Hessian objective `0.13775`; OBR_RTN relative output MSE `0.02367`, Hessian objective `0.02365`.
- `qwen25_15b_layer_reconstruction_gate_proj`: naive WANDA+RTN relative output MSE `0.07999`, Hessian objective `0.05823`; OBR_RTN relative output MSE `0.02381`, Hessian objective `0.00985`.
- These results support the core claim at scaled layer level: OBR-style compensation improves reconstruction error over direct pruning plus quantization while preserving 4-bit weights, 50% sparsity, and 8x compression.

## Remaining

- Expand the same benchmark to attention key/value/output and MLP up/down projections.
- If the expanded benchmark shows the same behavior, update scores and milestone to `core_claim_plus`.
- Full-model perplexity and zero-shot accuracy remain out of scope for the current scaled reproduction.

## Issues

- The login-node Python environment does not have `torch`, so local smoke execution could not run. Dependencies are declared in `environment/setup.sh` for the container overlay.
- Audit found the WANDA activation statistic was not using the RMS-style activation scale used by WANDA. This was fixed in `method/obr_core.py`.
- The scheduler-provided scratch log paths were not readable from this shell, but the job wrote the expected workspace artifacts under `outputs/` and `scoring/`.

## Deviations from Paper

- The paper evaluates full LLM perplexity and zero-shot accuracy after W4A4KV4 plus 50% sparsity. This benchmark scales the validation to real Qwen2.5-1.5B weight slices and synthetic calibration activations, measuring layer-output reconstruction instead of full language modeling. The OBR algorithmic steps are preserved.
- Hadamard/FlatQuant rotation and activation/KV quantization are not included in the first benchmark. The implemented method covers the paper's core weight-side OBR compensation for joint pruning and quantization.
