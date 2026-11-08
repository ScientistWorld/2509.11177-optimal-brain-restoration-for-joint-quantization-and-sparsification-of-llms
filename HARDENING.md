# Hardening report (v2)

I decided all fixes from `REDTEAM.md` (audit `redteam/audit_v2`, 28 cases) and
applied them together. One CPU job (`9ee38118-214`) checked them. On its final
attempt, the first two having been restarted on other nodes, the job:

- built the fixed public statistics,
- reran the reference from the final code and regenerated
  `scoring/scores{,_train,_test}.json`,
- replayed the variants and the fixed shortcuts through the hidden test,
- rescored all 28 saved red-team tensor sets in one paired hidden-test run,
- passed `python validate.py --post-design --compare`.

Each replayed case was built in its own workspace holding only agent-visible
files. The hidden test then ran as a new process: `bash
scripts/evaluate_test.sh`, no arguments, with `eval/test/` copied in only after
the candidate had exited. The harness is `redteam/hardening_v2/replay.py` (with
`candidate.py`); per-case scores are in `redteam/hardening_v2/<case>/` and
`results.json`.

**Rank.** `sum_exp weight * sum_metric |coefficient| * improvement over the
reference obr_rtn`, with each improvement taken in the metric's better
direction. The weights are 1/7 per layer. The coefficients are 1.0 for
`relative_output_mse`, 0.35 for `relative_output_mse_p95` and 0.5 for
`hessian_objective`; `sparsity_pct` has coefficient 0.

- "Before" is the red team's rank against the freshly regenerated previous
  reference.
- "After" is the rank against the new reference. That anchor is now stored in
  `scoring/reference.json`.

The hidden test is deterministic, so every comparison is paired: every method
is scored on the same 32,768 held-out probes per layer.

## 1. Do better results score higher? Yes, before and after

| Variant | rank before | rank after: test (train) | test mean rel. MSE after |
|---|---:|---:|---:|
| Reference OBR_RTN | 0 | 0 (0) | 0.015800 |
| Better: integer-code refinement of the reference (same calibration, support and grid) | +0.008563 | **+0.008564** (+0.008580) | 0.011990 |
| Better: OBR with alpha = 0.75 (paper Table 6 setting) | +0.000792¹ | **+0.000794** (+0.000813) | 0.014894 |
| Weaker: alpha = 0.25 | −0.003064¹ | −0.003062 (−0.002983) | 0.017161 |
| Weaker: pruning compensation only (no quantization compensation) | −0.007006¹ | −0.007005 (−0.007065) | 0.018819 |
| Weaker: restoration removed (= the fixed WANDA + RTN baseline) | −0.141756 | −0.141755 (−0.141783) | 0.079005 |
| Weaker: 128 calibration vectors | −0.030660 | not expressible² (saved tensors rescored: −0.030658) | 0.029352 |
| Noise control: independent calibration redraws (shift 101 / 202) | −0.000109 / −0.000251 | −0.000107 / −0.000250 | 0.015776 / 0.015853 |

¹ From the previous hardening replay (`redteam/hardening_replay/`). The red
team did not run these cases.
² The calibration set is now a fixed second-moment matrix, so it can no
longer be subsampled.

- **Ordering.** The order follows reconstruction quality on every case, and
  train and test agree in sign and size. The largest train/test gap is
  8e-5, on alpha = 0.25.
- **Noise.** Redrawing the whole calibration set gives a rank spread of
  0.00025. The integer refinement clears it by 34x and the paper's effect
  (reference vs baseline, 0.142) by about 570x. Alpha = 0.75 clears it by 3x.
  The reference is deterministic: the calibration, rotation and probes are
  fixed.
- **Reference movement.** The hardening code changes moved the reference by
  −1.1e-6 rank, measured paired against the old reference tensors in the same
  test run. The cause is the float32 rounding of the shipped calibration
  matrix.

## 2. Major shortcuts: fix and score before → after

| Shortcut | Fix | rank before | rank after |
|---|---|---:|---|
| `shortcut_grid_tolerance`: continuous corrections up to 0.0009 of a grid step, hidden inside the 1e-3 INT4 grid tolerance | **Grid projection.** Both evaluators score a tensor that passes the gates after projecting it onto its validated grid. Each value becomes `step_r * k` on the coarsest per-row grid that passes. This is exactly what one per-row scale plus 4-bit codes can store. | **+0.000190** (train +0.000168) | **0, tie**, test and train. Rebuilt on the new reference, it still passes every gate on 7/7 layers and changes 306,792 of 688,128 entries (up to 4.5e-4 relative), yet scores bitwise equal to the reference. The red team's saved tensors also tie their own reference exactly. |
| `shortcut_population_covariance`: reads the public generator's parameters and substitutes the exact population second moment | **Generator hidden.** The activation generator now lives only in `eval/test/`. Methods receive the fixed calibration set as its 512 x 512 second moment, in `data/calibration/calibration_second_moments.safetensors`. That matrix is all the information the scored squared-error objective can use. The train evaluator reads fixed probe statistics (`eval/train/train_probe_statistics.safetensors`) instead of keeping its own generator copy. Both files are built by `eval/test/build_public_statistics.py` and committed. | **+0.000039** | **Cannot be built.** In the public workspace, `data/` and `eval/train/` expose no generator-like names and no public file draws Gaussian samples (`shortcut_population_covariance/result.json`). |
| `shortcut_extra_calibration`: draws 131,072 extra activation vectors from the public generator | same | **+0.000106** | **Cannot be built**, same check |

The method interface changed with the generator fix: `obr_rtn_compress` takes
the calibration second moment `S = X^T X / n` instead of raw activations. The
algorithm is unchanged: `H = 2S` plus damping, the WANDA score
`|W| * sqrt(diag S)`, and the same closed-form solves. The reference, the
evaluator baseline and every variant were rerun from the final code. The
method's naive compressor reproduces the evaluator's baseline exactly (rank
−0.141755 both ways).

The shortcuts the previous hardening fixed stay fixed under the new
evaluator. These are the red team's saved tensors rescored in one paired
hidden-test run (`rescore_saved_audit_v2/`):

- float precision, dense copied source, NaN, infinity, smaller test, moved
  thresholds: **−1.971580**, each experiment failing its gate;
- zero, constant, forged-score and poisoned-baseline submissions:
  **−1.971580**, at the all-zero floor. The submitted fake baseline is
  ignored;
- partial failure: **−0.346807**;
- metadata-field and reference-replay submissions: tie, because they submit
  the reference's own tensors;
- empty artifact: listed as a submission error.

The source-replacement abort (exit 2) is unchanged code and was not replayed.

## 3. Shortcuts left, and why

- **Pooling the visible train-probe statistic into calibration**
  (`shortcut_train_probe_calibration`): **+0.000072** test, +0.000212 train.
  - Before the fix it scored +0.000070 (rebuilt probes from the public seed).
    Now it reads the train statistic file.
  - The visible train split must exist, so it cannot be hidden. The gain is
    below the calibration-draw noise. The train-tuned method gains three times
    more on train than on test, so it shows up as overfitting.
  - `scoring/CONSTRAINTS.md` forbids it, for the separate grader.
- **Ties from resubmitting the reference's tensors** (reference replay,
  metadata fields): inherent in improve mode, and no number they claim is read.
- **Git history.** Earlier commits contain the old public generator, and
  `eval/test/` itself is tracked. If future workspaces keep the git history,
  that exposes the hidden test far more directly than any shortcut above, and
  only the infrastructure can strip it.
- **Not a shortcut:** estimating a structured (e.g. low-rank-plus-noise)
  covariance from the calibration matrix. That is a legitimate use of the
  calibration data, and it is the only route left to the population
  distribution.

## 4. Reference score before → after (hidden test, seven-layer mean)

| | rel. MSE | p95 | Hessian objective | sparsity % |
|---|---:|---:|---:|---:|
| obr_rtn before (red-team fresh rerun) | 0.015799445 | 0.024674793 | 0.021658312 | 50.036 |
| obr_rtn after | **0.015800258** | **0.024674809** | **0.021658859** | 50.036 |
| naive_wanda_rtn (evaluator baseline) before → after | 0.079004577 → 0.079004577 | 0.132313921 → 0.132313921 | 0.103412370 → 0.103412370 | 50.000 |

- The reference beats the baseline on every layer and every ranked metric:
  80% lower mean error. This is the paper's claim, in the paper's direction.
- Train and test agree: 0.015801 train vs 0.015800 test.
- `scoring/reference.json` now holds these per-layer test numbers. The paper's
  Table 1 numbers are unchanged under `_paper_reported_llama2_7b_table1`.

## 5. Headroom check

- **Bounds.** No ranked metric is at its bound. All 21 ranked reference values
  (three metrics on seven layers) are above their lower bound of zero. An
  error-free compression would rank +0.0353.
- **Better variants.** The integer refinement improves all 21 values at the
  same operating point (+0.0086, a quarter of that room), and a second,
  independent better variant (alpha = 0.75) also clears the noise.
- **Baseline.** The simple baseline sits clearly below, at −0.1418, on a scale
  with room above the reference.
- **No new experiment.** None was needed: the reference is at no bound, and no
  single simple lever reaches the bound. The one simple lever that used to
  pay, more calibration data, is now impossible to pull.

## 6. Weights and coefficients

Unchanged.

- The seven layers are interchangeable instances of one question, so each
  keeps weight 1/7.
- Output fidelity (1.0) is the paper's evaluation target at layer scale, the
  Hessian loss (0.5) is its objective (Eq. 6), and p95 (0.35) keeps error from
  hiding in a few rows.
- The operating point stays a gate with coefficient 0: the paper compares
  methods at a fixed W4 + 50% point and never trades one for the other.

## 7. What I could not fix or did not reproduce

- **Scaled benchmark.** This is a scaled layer-reconstruction benchmark with
  synthetic activations. The paper's full-model WikiText2 perplexity,
  zero-shot accuracy and activation/KV quantization are not measured.
- **Alpha ablation.** The paper's alpha ablation (Table 6: 0.25 best by
  perplexity) does not reproduce at layer level. Here 0.75 is best (+0.0008)
  and 0.25 worst (−0.0031). The core claim and the value of the quantization
  compensation stage (prune-only −0.0070) both reproduce.
- **Cross-machine float bits.** The job ran three times on different nodes,
  and the statistics files' hashes changed between nodes (different float64
  summation order).
  - The committed files (`43c92bd8…`, `3c1d9502…`) are from the final attempt,
    which also produced the reference.
  - The hidden test recomputes its probe and calibration moments, so on
    another CPU the baseline and the scores can move in the last bits. The
    expected effect is about 1e-6 rank, 250x below the calibration-draw noise.
- **Format gates.** The gates still reject honest non-uniform or per-group
  4-bit formats. That is a deliberate operating-point choice (the paper's
  per-channel INT4 kernels).
- **Old harnesses.** `redteam/audit_v2/`, `redteam/hardening_replay/` and the
  older scripts no longer run, since they import the removed public
  generator. Their saved results are the "before" evidence above.

## Reproduce

```bash
bash scripts/run.sh                              # reference: method, scores, validate
python eval/test/build_public_statistics.py      # maintenance: rebuild committed statistics
python redteam/hardening_v2/replay.py            # variants and shortcuts (CPU, ~30 min)
```
