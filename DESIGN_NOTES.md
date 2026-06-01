# Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; train invokes `eval/train/` and writes `scoring/scores_train.json`, while test invokes `eval/test/` and writes `scoring/scores_test.json`.
- Confirmed neither script has a hardcoded `METHOD_NAME` default; both score methods listed in the method-produced artifact.
- Checked `eval/train/` and `eval/test/` for cross-imports and shared helpers inside either slice. Both import only the neutral `data/` helper.
- Confirmed evaluators read `outputs/obr_layer_benchmark/artifact.json` and `compressed_weights.safetensors`; they do not rerun the method inline or trust method-reported metric values.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

## Changed

- Added `relative_output_mse_p95` to train, test, and the root evaluator. This scores the 95th percentile per-output-row relative MSE so a method cannot improve the mean by sacrificing a small set of rows without being visible.
- Added `sparsity_error_pct` and `weight_bits_error` to train, test, and the root evaluator. These explicitly measure adherence to the W4 / 50% sparsity constraint instead of only rewarding higher sparsity or higher nominal compression.
- Reduced the positive coefficients for raw `sparsity_pct`, raw `weight_bits`, and `compression_factor` in the layer benchmark entries, and added stronger constraint-error coefficients. This makes the score less gameable by pushing compression settings away from the paper's fixed constraint.
- Added required `description` fields to every metric entry in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The new p95 and constraint-error metrics were added by static edit only; the runner should execute train and test evaluators and confirm the new keys appear in both score files.
- `weight_bits` and `weight_bits_error` still use the method artifact's declared bit width. This matches the current artifact interface, but a stronger future design would verify representable quantization levels from the tensor or require explicit quantized integer artifacts.
- The held-out split currently changes only the deterministic activation seed. That should catch direct overfit to visible probes, but it is not a domain-shift stress test. If later runtime results show train/test gaps are too small for shortcut methods, add a matched-difficulty activation perturbation in test.
- The full-model paper table remains in `reference.json` as reference context, but the train/test evaluators score the seven scaled layer-reconstruction experiments only.
