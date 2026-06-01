# Progress

## What Works

- Paper analysis is complete enough to implement the core algorithm: WANDA mask, Hessian approximation, pruning compensation, quantization compensation, and final RTN quantization.
- Workspace scripts, briefing files, scoring files, and method/eval separation are in place.
- `python validate.py --reference-only` passes on the login node.
- Audit confirmed that `eval/` reads method artifacts and does not import from `method/`.

## Results

- No benchmark result has completed yet. The next submitted CPU test job will run the method and evaluator.

## Remaining

- Run the benchmark inside the container after dependency installation.
- Inspect whether OBR_RTN beats naive WANDA+RTN on held-out layer reconstruction.
- If the scaled result supports the claim, update `scores.json`, `PROGRESS.md`, and milestone status.

## Issues

- The login-node Python environment does not have `torch`, so local smoke execution could not run. Dependencies are declared in `environment/setup.sh` for the container overlay.
- Audit found the WANDA activation statistic was not using the RMS-style activation scale used by WANDA. This was fixed in `method/obr_core.py`.

## Deviations from Paper

- The paper evaluates full LLM perplexity and zero-shot accuracy after W4A4KV4 plus 50% sparsity. This first benchmark scales the validation to real Qwen2.5-1.5B weight slices and synthetic calibration activations, measuring layer-output reconstruction instead of full language modeling. The OBR algorithmic steps are preserved.
- Hadamard/FlatQuant rotation and activation/KV quantization are not included in the first benchmark. The implemented method covers the paper's core weight-side OBR compensation for joint pruning and quantization.
