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
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer benchmark in the container, regenerated artifact-derived `scoring/scores.json`, and passed `python validate.py --compare`.
- Current turn audit found the committed scripts should regenerate train/test
  scoring alongside the main score file. `scripts/run.sh` and
  `scripts/reproduce.sh` now run all three evaluators before validation.
- Follow-up audit compared the implementation with the official OBR release.
  The paper pseudocode writes a negative compensation sign, while the released
  code adds the Cholesky solve result; the reproduction keeps the released-code
  direction and documents the notation issue in `method/obr_core.py`.
- `prune_n` and `prune_m` are now exposed in the method API and benchmark runner,
  enabling the same N:M semi-structured pruning knob used by the paper.
- Final verification refresh job `5cb30d9e-6fa` completed successfully in the
  container. It regenerated `scoring/scores.json`, `scoring/scores_train.json`,
  and `scoring/scores_test.json` with the current evaluator schema and passed
  `python validate.py --post-design --compare`.

## Results

- Completed deterministic Hadamard-rotated Qwen2.5-1.5B layer reconstruction benchmark at W4 and 50% target sparsity.
- `qwen25_15b_layer_reconstruction_q_proj`: naive WANDA+RTN relative output MSE `0.07633`, Hessian objective `0.17876`; OBR_RTN relative output MSE `0.02567`, Hessian objective `0.02781`.
- `qwen25_15b_layer_reconstruction_k_proj`: naive MSE `0.07922`; OBR_RTN MSE `0.02743`.
- `qwen25_15b_layer_reconstruction_v_proj`: naive MSE `0.08068`; OBR_RTN MSE `0.02646`.
- `qwen25_15b_layer_reconstruction_o_proj`: naive MSE `0.07861`; OBR_RTN MSE `0.02552`.
- `qwen25_15b_layer_reconstruction_gate_proj`: naive MSE `0.07829`; OBR_RTN MSE `0.02713`.
- `qwen25_15b_layer_reconstruction_up_proj`: naive MSE `0.07934`; OBR_RTN MSE `0.02579`.
- `qwen25_15b_layer_reconstruction_down_proj`: naive MSE `0.07871`; OBR_RTN MSE `0.02682`.
- Across all seven slices, OBR_RTN reduced average relative output MSE from `0.07874` to `0.02640` and average Hessian objective from `0.10184` to `0.01630`, an 84.0% Hessian-objective reduction, while preserving 4-bit weights and the sparse-compression constraint.
- Recomputed OBR_RTN sparsity is `51.59%` to `51.75%` because the final RTN step can quantize additional small compensated weights to exact zero. This remains within the evaluator's 45-55% constraint window and increases the measured compression factor to about `8.26x`-`8.29x`.
- These results support `core_claim_plus` at scaled layer level: OBR-style compensation improves reconstruction error over direct pruning plus quantization under the same compression constraints on both attention and MLP projection slices.

## Remaining

- Full-model perplexity and zero-shot accuracy remain out of scope for the current scaled reproduction.
- Higher milestones would require adding activation/KV quantization and full-model language-model evaluation.

## Issues

- Continuing audit on 2026-06-01 found that the source code had been upgraded to
  deterministic Hadamard rotation, but the existing `outputs/obr_layer_benchmark`
  artifact and `scoring/scores.json` were still from the older non-rotated
  benchmark. Job `fefc670a-49f` resolved this by regenerating rotated artifacts
  and scores in the container.
- The previous `reference.json` used ideal zero placeholders for scaled layer-MSE targets. It now includes paper-reported Llama2-7B Table 1 numbers and separately labels the scaled benchmark anchors.
- Job `0d298684-38b` reached tensor artifact writing but failed because `safetensors.torch.save_file` requires NumPy and the container overlay did not install it. Added `numpy` to `environment/setup.sh`.
- The login-node Python environment does not have `torch`, so local smoke execution could not run. Dependencies are declared in `environment/setup.sh` for the container overlay.
- Audit found the WANDA activation statistic was not using the RMS-style activation scale used by WANDA. This was fixed in `method/obr_core.py`.
- The scheduler-provided scratch log paths were not readable from this shell, but the job wrote the expected workspace artifacts under `outputs/` and `scoring/`.
- `scoring/scores.json` was generated before the evaluator added p95 and
  explicit constraint-error fields. Final verification job `5cb30d9e-6fa`
  resolved this by regenerating the score files from the current evaluator.

## Deviations from Paper

- The paper evaluates full LLM perplexity and zero-shot accuracy after W4A4KV4 plus 50% sparsity. This benchmark scales the validation to real Qwen2.5-1.5B weight slices and synthetic calibration activations, measuring layer-output reconstruction instead of full language modeling. The OBR algorithmic steps are preserved.
- Activation/KV quantization is not included in the first benchmark. The implemented method covers deterministic Hadamard rotation and the paper's core weight-side OBR compensation for joint pruning and quantization.

## Iteration 11 (hardening)

- Scoring rebuilt so better reconstructions rank higher and constraint
  violations score as failures. Details, before/after scores and leftovers:
  `HARDENING.md`. Replay harness: `redteam/hardening_replay/replay.py`.

## Iteration 12 (hardening v2)

- Grid-projected scoring and a hidden activation generator. The calibration
  set ships as a fixed second-moment matrix (`data/calibration/`), and the
  train probes as fixed statistics (`eval/train/`). Both are built by
  `eval/test/build_public_statistics.py`.
- OBR now consumes the calibration second moment. The algorithm is unchanged.
- Before/after scores, the shortcuts left open and the headroom check are in
  `HARDENING.md`. The replay harness is `redteam/hardening_v2/replay.py`.

## Iteration 13 (hardening v3: whole-model benchmark)

- The benchmark is now the whole Qwen2.5-1.5B-Instruct: W4 + 50% sparsity,
  real WikiText-2 calibration, perplexity and zero-shot accuracy on hidden
  text. The earlier sections of this file describe the retired layer-slice
  benchmark.
- Code:
  - `data/qwen_w4.py` (model, basis, evaluation; identical copies in
    `eval/train/` and `eval/test/`);
  - `method/obr_core.py`, `method/compress_qwen.py`;
  - `eval/test/build_text_data.py`.
- Results, shortcuts and limitations: `HARDENING.md`. Audit harness:
  `redteam/hardening_v3/run_cases.sh`.
