# Progress

## What Works

- Paper analysis is complete enough to implement the core algorithm: WANDA mask, Hessian approximation, pruning compensation, quantization compensation, and final RTN quantization.
- Workspace scripts, briefing files, scoring files, and method/eval separation are in place.
- The benchmark now applies deterministic Hadamard rotation to both weight slices and calibration/test activations before the paper's pruning, OBR compensation, and quantization steps. The evaluator reconstructs the same rotation independently from artifact metadata.
- Continuing-agent audit found that the previous evaluator trusted method-reported metrics. This has been fixed: methods now write compressed tensor artifacts, and `eval/` recomputes reconstruction and compression metrics independently.
- `python validate.py --reference-only` passes on the login node.
- Audit confirmed that `eval/` reads method artifacts and does not import from `method/`.
- The first container benchmark completed successfully and produced real `scores.json` values from method artifacts.
- The expanded seven-layer benchmark completed successfully and `python validate.py --compare` passes.
- Job `b744d78e-86e` revalidated the corrected tensor-artifact pipeline in the container: `method/` wrote compressed weights, `eval/` recomputed scores independently, and all structure checks passed.

## Results

- Completed scaled Qwen2.5-1.5B layer reconstruction benchmark at W4 and 50% sparsity.
- `qwen25_15b_layer_reconstruction_q_proj`: naive WANDA+RTN relative output MSE `0.07803`, Hessian objective `0.13775`; OBR_RTN relative output MSE `0.02367`, Hessian objective `0.02365`.
- `qwen25_15b_layer_reconstruction_k_proj`: naive MSE `0.08128`; OBR_RTN MSE `0.02352`.
- `qwen25_15b_layer_reconstruction_v_proj`: naive MSE `0.07668`; OBR_RTN MSE `0.02258`.
- `qwen25_15b_layer_reconstruction_o_proj`: naive MSE `0.06904`; OBR_RTN MSE `0.02346`.
- `qwen25_15b_layer_reconstruction_gate_proj`: naive MSE `0.07776`; OBR_RTN MSE `0.02251`.
- `qwen25_15b_layer_reconstruction_up_proj`: naive MSE `0.07711`; OBR_RTN MSE `0.02282`.
- `qwen25_15b_layer_reconstruction_down_proj`: naive MSE `0.08062`; OBR_RTN MSE `0.02412`.
- Across all seven slices, OBR_RTN reduced average relative output MSE from `0.07722` to `0.02324` and average Hessian objective by about 82%, while preserving 4-bit weights, 50% sparsity, and 8x compression.
- Recomputed OBR_RTN sparsity is `51.06%` to `51.86%` because the final RTN step can quantize additional small compensated weights to exact zero. This remains within the evaluator's 45-55% constraint window and increases the measured compression factor slightly above 8x.
- These results support `core_claim_plus` at scaled layer level: OBR-style compensation improves reconstruction error over direct pruning plus quantization under the same compression constraints on both attention and MLP projection slices.

## Remaining

- Rerun the seven-layer benchmark in the container after adding Hadamard rotation and update `scoring/scores.json` with the new artifact-derived metrics.
- Full-model perplexity and zero-shot accuracy remain out of scope for the current scaled reproduction.
- Higher milestones would require adding activation/KV quantization and full-model language-model evaluation.

## Issues

- Continuing audit on 2026-06-01 found that the source code had been upgraded to
  deterministic Hadamard rotation, but the existing `outputs/obr_layer_benchmark`
  artifact and `scoring/scores.json` were still from the older non-rotated
  benchmark. A rerun is required before restoring `core_claim_plus`.
- The previous `reference.json` used ideal zero placeholders for scaled layer-MSE targets. It now includes paper-reported Llama2-7B Table 1 numbers and separately labels the scaled benchmark anchors.
- Job `0d298684-38b` reached tensor artifact writing but failed because `safetensors.torch.save_file` requires NumPy and the container overlay did not install it. Added `numpy` to `environment/setup.sh`.
- The login-node Python environment does not have `torch`, so local smoke execution could not run. Dependencies are declared in `environment/setup.sh` for the container overlay.
- Audit found the WANDA activation statistic was not using the RMS-style activation scale used by WANDA. This was fixed in `method/obr_core.py`.
- The scheduler-provided scratch log paths were not readable from this shell, but the job wrote the expected workspace artifacts under `outputs/` and `scoring/`.

## Deviations from Paper

- The paper evaluates full LLM perplexity and zero-shot accuracy after W4A4KV4 plus 50% sparsity. This benchmark scales the validation to real Qwen2.5-1.5B weight slices and synthetic calibration activations, measuring layer-output reconstruction instead of full language modeling. The OBR algorithmic steps are preserved.
- Activation/KV quantization is not included in the first benchmark. The implemented method covers deterministic Hadamard rotation and the paper's core weight-side OBR compensation for joint pruning and quantization.
