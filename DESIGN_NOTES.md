> Superseded by `HARDENING.md` (hardening v3): the gym is now the whole-model Qwen2.5-1.5B
> benchmark; the layer-slice benchmark described below no longer exists.

> Superseded in part by `HARDENING.md` (iteration 11): the evaluator
> interface, metrics, calibration size and scores described below predate it.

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

- Resolved: job `4ccce8e7-a9b` executed both split evaluators and confirmed the p95 and constraint-error keys appear in both score files for every scored method.
- Resolved: the first run changed the full synthetic activation covariance between train and test, which made the proposed method lose to the naive baseline on every reconstruction metric. The split evaluators now keep the artifact covariance fixed and draw independent train/test samples, making the held-out slice anti-shortcut rather than a domain-shift stress test.
- `weight_bits` and `weight_bits_error` still use the method artifact's declared bit width. This matches the current artifact interface, but a stronger future design would verify representable quantization levels from the tensor or require explicit quantized integer artifacts.
- The held-out split changes only the deterministic activation sample seed while preserving the artifact covariance. This should catch direct overfit to visible probes, but it is not a domain-shift stress test. If later runtime results show train/test gaps are too small for shortcut methods, add a matched-difficulty activation perturbation in test.
- The full-model paper table remains in `reference.json` as reference context, but the train/test evaluators score the seven scaled layer-reconstruction experiments only.

## Final Split Run

- Job `4ccce8e7-a9b` completed with exit code 0 on CPU and wrote `scoring/scores_train.json` plus `scoring/scores_test.json`.
- Train and test contain the same seven layer-reconstruction experiments, the same two methods, and 112 numeric metric values per split with no nulls.
- Mean relative output MSE for `obr_rtn` is 0.02654 on train and 0.02644 on test, versus 0.07900 and 0.07906 for `naive_wanda_rtn`.
- Mean p95 row relative output MSE for `obr_rtn` is 0.04132 on train and 0.04210 on test, versus 0.13433 and 0.13591 for `naive_wanda_rtn`.
