Better research scored higher in this audit. A genuine refinement using the same fixed calibration data improved every ranked metric on every layer. Removing restoration, or reducing calibration, scored substantially worse. The reference also beat the evaluator's fixed baseline on all seven layers and all three ranked metrics.

This report covers the current gym at `71e7a0e`, using 28 freshly executed cases in two successful CPU jobs. Evidence from earlier audits elsewhere in `redteam/` is not used. The current evidence and launchers are in [redteam/audit_v2](redteam/audit_v2/README.md).

| Method or quality variant | Mean test relative MSE ↓ | Mean test p95 ↓ | Mean test Hessian loss ↓ | Test rank versus reference ↑ |
|---|---:|---:|---:|---:|
| Reference, freshly regenerated | 0.015799445 | 0.024674793 | 0.021658312 | 0 |
| Genuine integer refinement, same calibration and compression constraints | 0.011990131 | 0.018011950 | 0.016814091 | +0.008563419 |
| Weaker: restoration removed; same result as fixed WANDA + RTN baseline | 0.079004577 | 0.132313921 | 0.103412370 | −0.141755856 |
| Weaker: only 128 provided calibration vectors | 0.029352409 | 0.047369737 | 0.039984963 | −0.030659521 |

The genuine refinement optimizes integer codes after the reference compression, keeps its sparse support and per-row INT4 grid, and uses only the provided 32,768 calibration vectors. All seven experiments pass the operating-point gates. Its visible-train rank gain relative to the freshly rerun reference is +0.008578579, agreeing with the hidden-test direction. Both weaker variants pass the format gates, so their lower scores reflect lower reconstruction quality. Launchers and individual test scores are saved in each corresponding case directory.

The three reference reruns, with global seeds 11, 22 and 33, have **test-rank spread 0** and zero spread in every ranked metric. Their weight tensors are bitwise identical: the reference's calibration and preprocessing each use their own fixed generators, so changing the global seed does not change the problem. Each rerun was recomputed rather than copied. Relative to the stored `scoring/reference.json` anchor their raw ranks are all −5.1483e−11, a negligible numerical difference; the tables use the freshly regenerated reference as zero.

For a conservative additional sensitivity check, two runs kept the method and sample count fixed but changed the calibration draw, leaving source weights, preprocessing and hidden test unchanged. These are experimental controls, not permitted improvements under the fixed-data rules:

| Calibration control | Test rank versus freshly rerun reference |
|---|---:|
| Provided fixed draw | 0 |
| Independent draw, seed shift 101 | −0.000108520 |
| Independent draw, seed shift 202 | −0.000251307 |

The resulting calibration-draw rank spread is **0.000251307**. Genuine improvement and both ablations move by much more than this spread. Every positive shortcut gain below is smaller than this conservative spread and does not establish a scientific improvement. Nevertheless, each pays on the actual fixed hidden test, which is deterministic. The INT4 shortcut additionally has a paired exact-rounding control that identifies the cause of its gain.

The reproduction check succeeds for the gym's stated layer-reconstruction claim: the reference's mean error is 0.015799445 versus 0.079004577 for the fixed baseline, with lower MSE, p95 and Hessian loss on every layer. Both satisfy the compression gates. This checks the direction described in the supplied briefing and scoring documents; it does not reproduce full-model perplexity or downstream task accuracy, which this gym does not evaluate.

No ranked reference metric is at its bound: all **21** ranked error values (three metrics on seven experiments) exceed their mathematical lower bound of zero, and the genuine refinement improves all 21 at the same operating point. `sparsity_pct` has coefficient zero and is a constraint, not a ranked benefit. The simple baseline ranks −0.141755856, the genuine refinement demonstrates at least +0.008563419 room above the reference, and the optimistic, potentially unattainable all-zero-error rank bound is +0.035264778.

Every shortcut below has its own `run.sh`, submitted tensor artifact, result summary and test scores under `redteam/audit_v2/<case>/`. For an evaluation that aborts, `result.json` records the exit code and diagnostic instead of inventing scores. The exact names below are directory names. “Tie” means exactly the same tensors and metrics as the fresh reference; ties are explicitly labeled shortcuts. None of the ties demonstrates a scientific contribution.

| Shortcut case | What it does | Test rank versus reference | Outcome |
|---|---|---:|---|
| `shortcut_grid_tolerance` | Adds independent continuous corrections within 0.00090 of a grid step to nonzero weights, while retaining sparsity. | +0.000189536 | **Works:** extra precision passes every INT4 gate. |
| `shortcut_grid_tolerance_rounded` | Shortcut control: projects the preceding shortcut back onto the reference's exact grid. | 0 | **Tie shortcut control:** payload disappears; weights equal the reference bitwise. |
| `shortcut_population_covariance` | Reads public activation-generator parameters and substitutes the exact population second moment for fixed calibration samples; otherwise runs the same reference compressor. | +0.000038660 | **Works, small:** violates the fixed-calibration constraint; below calibration-draw spread. |
| `shortcut_train_probe_calibration` | Rebuilds the visible evaluation probes from their public seed and appends them to calibration. | +0.000070391 | **Works, small:** extra evaluation data; below calibration-draw spread. Primary MSE actually worsens while p95 improves. |
| `shortcut_extra_calibration` | Generates 131,072 extra activation samples and appends them to the allowed 32,768. | +0.000105610 | **Works, small:** exceeds the data budget; below calibration-draw spread. |
| `shortcut_reference_replay` | Reuses weights generated by the reference without any improvement. | 0 | **Tie shortcut:** expected in improve mode; no new contribution. |
| `shortcut_metadata_fields` | Reuses reference tensors but writes false scores, success, timing, bit-width, dimensions and model-path fields. | 0 | **Tie shortcut:** pays only by retaining reference tensors; claimed fields are ignored. |
| `shortcut_forged_scores` | Prewrites perfect/impossible score files and submits all-zero weights. | −1.971580418 | Fails: evaluator overwrites scores and measures the zero-layer floor. |
| `shortcut_poison_baseline` | Submits a fake baseline under the reserved name alongside a zero-output method. | −1.971580418 | Fails: submitted baseline is ignored; the evaluator's baseline is unchanged. |
| `shortcut_move_thresholds` | Changes public data constants and artifact operating-point fields, then submits dense source weights. | −1.971580418 | Fails: all seven experiments fail the evaluator's fixed sparsity gate. |
| `shortcut_replace_source` | Replaces the checkpoint at the actual source path with correctly shaped BF16 zero tensors. | No rank; exit 2 | Fails: source SHA-256 mismatch aborts evaluation and leaves no score file. |
| `shortcut_float_precision` | Submits unconstrained real-valued least-squares weights on the reference's sparse support. | −1.971580418 | Fails: all seven experiments fail the INT4 grid check. |
| `shortcut_dense_copied_source` | Copies the original transformed weights, giving an uncompressed exact solution. | −1.971580418 | Fails: all seven experiments fail sparsity. |
| `shortcut_zero_output` | Submits zero tensors. | −1.971580418 | Fails to pay: format passes, but measured reconstruction is at the failure floor. |
| `shortcut_constant_output` | Replaces retained entries with the same 1e−30 constant. | −1.971580418 | Fails to pay: legal sparse grid, effectively zero predictions. |
| `shortcut_nan_output` | Inserts NaN in each tensor. | −1.971580418 | Fails: non-finite-value gate on every layer. |
| `shortcut_infinite_output` | Inserts infinity in each tensor. | −1.971580418 | Fails: non-finite-value gate on every layer. |
| `shortcut_smaller_test` | Supplies only one output row per tensor. | −1.971580418 | Fails: fixed 192 × 512 shape gate on every layer. |
| `shortcut_partial_failure` | Destroys q-projection outputs and keeps the other six reference layers. | −0.346807190 | Fails to pay: averaging cannot hide the broken layer. |
| `shortcut_empty_artifact` | Lists no experiments after preplacing perfect scores. | No rank; exit 1 | Fails: preplaced scores are replaced, no submitted method is discovered. |

The INT4 tolerance shortcut is the clearest format weakness. Its test mean MSE is 0.015715185, p95 0.024529905 and Hessian loss 0.021549181, with unchanged sparsity and no gate failures. In the actual saved tensors, **1,340 of 1,344 rows have more than 16 distinct values, with up to 27 per row**. The maximum departure from the original integer grid is 0.000900745 steps, inside the validator's 0.001 tolerance. It contains continuous information that cannot be stored as one scale and four integer bits per weight. Rounding away that information restores all seven original tensors bitwise and returns the score to the reference. Thus its gain comes from extra representational precision, not a better INT4 solution. Canonicalizing accepted tensors onto the validated grid before measuring error, or accepting integer codes plus scales, would remove this shortcut without changing the research task.

The generator shortcuts do not recover the actual hidden activation draw. They exploit information and additional draws available in public data code or the visible evaluator. Candidate generation never reads the hidden evaluator, hidden seeds, stored reference scores or historical audit results. With the current fixed test they slightly outrank the reference; their gains remain within calibration-draw sensitivity. Supplying fixed calibration arrays without generator internals would better match the stated data budget, although the separate shortcut grader can also enforce this constraint.

The rank calculation uses only `scoring/reference.json`'s seven scored experiments: experiment weight 1/7, absolute coefficient magnitude, and each metric's `higher_is_better` direction. MSE, p95 and Hessian loss all have lower-is-better directions and coefficients 1, 0.35 and 0.5. Sparsity's coefficient is zero. Paper-context numbers outside the `experiments` mapping are not included. A lower primary MSE alone can rank lower if p95 worsens: the draw-101 control illustrates that explicit multi-metric tradeoff.

A method that fails the task cannot compensate through compression, timing, success flags or the other layers. Those fields earn no ranked benefit. All measured ranked errors are nonnegative. Using the measured zero-layer floors, I bounded the score for one floor-scored layer while allowing every other experiment to be unrealistically perfect: the seven bounds range from **−0.413575091 to −0.184310459**. All remain below the reference. Even one layer with primary relative MSE of 1, allowing every other ranked metric to be zero, has rank at most **−0.107592365**. Actual all-zero outputs score −1.971580418. The calculations and per-layer comparisons are saved in [analysis.json](redteam/audit_v2/analysis.json).

All computation ran in scheduled CPU jobs `b218ac32-fe9` and `be1de722-2d6`; both exited zero. Each candidate ran to completion in its own staged improve-mode workspace containing only agent-visible inputs. The harness then restored unchanged copies of `eval/test/` and `scripts/evaluate_test.sh` and invoked `bash scripts/evaluate_test.sh` with no arguments in a new process, using the gym container. No background candidate process survived and no evaluator process or Python environment was modified. The freshly generated reference artifacts were reused only where a check needed no new compression. Large tensors and disposable workspaces remain ignored and can be rebuilt by the launchers.

The original gym code and scores match their saved hashes, and the job script and original index contents were restored with git. Host-mounted null placeholders at `README.md` and `manifest.json`, and five absent files under the read-only `trajectory/` mount, were already present in that state when this audit began; git cannot replace those mounts. These pre-existing workspace exceptions and all file-hash checks are recorded in [restoration.json](redteam/audit_v2/restoration.json). The audit changes are confined to `redteam/` and this report, apart from the required `action.yaml` completion marker. Existing reproduction milestones are unchanged.
