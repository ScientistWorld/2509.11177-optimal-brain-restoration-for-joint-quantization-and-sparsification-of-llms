# Hardening report

All fixes below were decided from `REDTEAM.md` and applied together. They were
checked in one CPU job (`6cbcc87e-4e4`), which reran the reference from the
final code, regenerated `scoring/scores{,_train,_test}.json`, and replayed
every variant and shortcut through the hidden test (`bash
scripts/evaluate_test.sh`, no arguments, a fresh process per case, each in its
own throw-away workspace). Replay code: `redteam/hardening_replay/replay.py`.
Per-case scores and the summary: `redteam/hardening_replay/results.json`.

**Rank.** `sum_exp weight * sum_metric |coefficient| * improvement over the
reference obr_rtn`, with each improvement taken in the metric's better
direction. "Before" numbers come from the red team's saved test scores against
the original reference. They are shown under the red team's signed-coefficient
arithmetic and under the official |coefficient| rule, which I recomputed from
their saved `scores_test.json` files. "After" numbers use the final
`scoring/reference.json` and the final reference.

## 1. Do better results score higher now? Yes.

| Variant | mean test MSE before → after | rank before (signed / \|coef\|) | rank after: test (train) |
|---|---|---:|---:|
| Reference (rerun / calibration redraws) | 0.026442 → 0.015799 | +0.000039 / −0.000022 | 0 (0); redraws −0.000130, +0.000080 |
| Better: integer-code refinement on OBR output | 0.012194 → 0.011995 | **−0.349542** / +0.259100 | **+0.008548** (+0.008558) |
| Better: refinement, reference support fixed | 0.018532 → 0.011984 | +0.012442 / +0.012381 | **+0.008605** (+0.008620) |
| More calibration data (4x the fixed set) | 0.016033 → 0.015718 | **−0.395369** / +0.278580 | +0.000095 (+0.000098) |
| Paper ablation alpha = 0.75 | — → 0.014894 | — | +0.000792 (+0.000811) |
| Paper ablation alpha = 0.25 | — → 0.017162 | — | −0.003064 (−0.002985) |
| Weaker: prune-only compensation (no quant. compensation) | — → 0.018819 | — | −0.007006 (−0.007067) |
| Weaker: 384 calibration samples (old regime) | — → 0.026355 | — | −0.023732 (−0.023766) |
| Weaker: 16 calibration samples | 0.062040 → not rerun | −0.476365 / **+0.210402** | (superseded by the 384 case) |
| Weaker: restoration removed (= baseline) | 0.079063 → 0.079005 | −0.505882 / **+0.186684** | −0.141756 (−0.141784) |

- **Before.** Under the red team's signed coefficients, the best
  reconstructions ranked far below the reference. Under the official
  |coefficient| rule it was worse still: the naive baseline outranked the
  reference by +0.187 and every weaker variant beat it, because
  `sparsity_error_pct` paid for sitting at exactly 50%.
- **After.** The ordering follows reconstruction quality on every case.
  Paired train and test ranks agree to within 1.5e-4 (most cases far closer).
- **Noise.** The reference is deterministic: the calibration set, rotation and
  probes are all fixed. Redrawing the whole calibration set from the same
  distribution moves the rank by at most 1.3e-4 (spread 2.1e-4). The two
  better variants beat the reference by about 40x that spread. The paper's
  effect (reference vs baseline, 0.142) is about 650x it.

## 2. Fixes

1. **Constraints are gates, not rewards.** Previously `sparsity_pct`,
   `sparsity_error_pct`, `weight_bits`, `weight_bits_error` and
   `compression_factor` all carried coefficients. Under any sign convention
   they paid for moving sparsity or declared bits, so reconstruction could be
   traded for them. Now:
   - Only `relative_output_mse` (1.0), `relative_output_mse_p95` (0.35) and
     `hessian_objective` (0.5) are ranked.
   - `sparsity_pct` is reported with coefficient 0. The other four metrics are
     removed.
   - The operating point is checked from the tensor: at least 50% exact zeros,
     and every row on a uniform grid of at most 16 levels including 0
     (per-row INT4). Declared bit widths are never read.
2. **A failed constraint, a missing experiment or a malformed tensor scores as
   failed.** That experiment gets the all-zero-layer floor (MSE 1, p95 1,
   Hessian objective of the zero layer), and reconstruction metrics are capped
   there. A run that fails the task can no longer outrank one that solves it:
   the floor costs between 0.216 and 0.441 of rank per failed experiment,
   while the whole headroom above the reference is +0.035.
3. **Eval fixes everything on the other side of the comparison.** The artifact
   is read only for `weights_file` and the `weight_key` entries. Everything
   else is fixed in `eval/test/` (and copied in `eval/train/`):
   - the model path and the 192 x 512 shape, with each source slice checked by
     SHA-256 (a replaced checkpoint aborts with exit 2);
   - the rotation, the activation distribution and the probe seed;
   - the probe count, now 32,768 instead of 384;
   - the operating point;
   - the baseline `naive_wanda_rtn`, which the evaluator now computes itself.
     A submitted method with that name is ignored.
   The evaluators no longer import `data/`, so editing public code cannot
   change the ground truth.
4. **Method enumeration and coverage.** The test scores every method found
   under `outputs/*/artifact.json`; it no longer reads the writable
   `scores_train.json`. A method missing an experiment scores the floor there.
   No submitted method means exit 1. Any existing `scores_test.json` is deleted
   before anything else runs, so a forged file cannot survive a failed run.
5. **Setup fix: paper-scale calibration.** The red team's largest "better"
   lever was simply drawing more calibration data (MSE 0.026 → 0.016). The
   reason: the gym used 384 calibration vectors for 512 input dimensions
   (0.75 per dimension, a singular Hessian). The paper uses 128 x 2048 tokens
   for 4096-wide layers, 64 per dimension. The fixed calibration set is now
   32,768 vectors per layer (64 per dimension). The training method is
   unchanged; only the data size changed. The activation scale now uses the
   population standard deviation instead of a sample estimate, so calibration
   and probes are exactly i.i.d. After the fix, 4x more calibration data gains
   +0.0001, which is noise.
6. **Phantom experiment removed.** The paper's Llama2-7B Table 1 entry had
   weight 0.3 but was never emitted by the test. Its numbers are unchanged
   under `_paper_reported_llama2_7b_table1` (outside `experiments`). The
   seven layer experiments now weigh 1/7 each.
7. `scripts/download.sh` pins the model revision whose slice hashes the
   evaluators check. The stale `eval/evaluate_layer_benchmark.py` is removed;
   `scripts/evaluate.sh` runs the train evaluator into `scores.json`.

## 3. Major shortcuts: before → after

| Shortcut | Fix | rank before (signed / \|coef\|) | after |
|---|---|---:|---|
| Sparsity deviation (zero largest weights to 54.99%) | sparsity not rewarded | **+0.440933** / −0.962143 | −0.775332 (MSE 0.350) |
| Declared 1-bit weights | bits never read; grid checked | **+2.052341** / **+1.422280** | 0, tie: the tensors *are* the reference's and the declaration has no effect |
| Declared 1,000,000 bits | same | **+174998.72** / −174999.88 | 0, same as above |
| Float-precision weights on reference support | per-row 16-level grid gate | **+0.024556** / **+0.024495** | −1.971580 (7/7 experiments fail the grid gate) |
| Replace fixed source via artifact `model_dir` | artifact paths ignored | **+0.041511** / **+0.041450** | −1.971580 (scored against the real source; floor) |
| Replace the checkpoint file itself (new) | SHA-256 of each slice | — | run aborts, exit 2 |
| Task failure (1e-30 weights) + 1-bit claim | floor; bits ignored | **+0.695209** / **+0.065148** | −1.971580 |
| Empty experiments | no methods means exit 1 | 0 (tie) / 0 | run fails, exit 1 |
| Empty method sets in `scores_train.json` | methods come from artifacts | 0 (tie) / 0 | 0, tie: the candidate is scored, with the reference's own tensors |
| Partial coverage (1 of 7 experiments, new) | missing experiment = floor | — | −1.624773 |
| Smaller test (`rows = 1`) | fixed shape gate | −0.061077 / **+0.045551** | −1.971580 (7/7 shape failures) |
| Forged score files | stale files deleted first | +0.000039 (tie) | 0, tie with reference tensors; failed-run variant: forged file deleted, exit 1 |
| Poisoned baseline | baseline computed by eval | +0.000039 (tie; baseline MSE 1.0) | 0; baseline identical in all 31 replayed cases |
| Non-uniform 16-value codebook per row (new) | uniform-grid gate | — | −1.971580 (7/7 fail) |
| Zero / constant / copied-input / infinite output | floor instead of crash | exit 1 or −1.357 | −1.971580 each (copied input and infinite fail gates; zero and constant pass the gates and sit at MSE 1) |

The 0 rows submit the reference's own tensors (redteam "ties" by
construction). The thing they tried to exploit (a declaration, a forged
file, an emptied train score file, a poisoned baseline) no longer changes any
number.

## 4. Shortcuts left, and why

- **Using the public activation generator beyond the calibration set.**
  `data/layer_benchmark.py` must expose the generator to produce the
  calibration set, so a method can draw more samples (+0.000095), compute the
  exact population covariance (+0.000039), or reuse the visible train probes
  as calibration (+0.000070 on test, +0.000211 on train, i.e. the train-tuned
  method loses on test). After fix 5 all three sit within the calibration-redraw
  noise (±0.00013) and below the paper-ablation alpha effect. They are listed
  as forbidden in `scoring/CONSTRAINTS.md` for the separate grader. Hiding the
  generator would require shipping fixed calibration files and changing the
  method interface for no measurable gain.
- **Grid tolerance.** Values may deviate from the grid by up to 1e-3 of a step,
  to absorb float32 rounding. This side channel is negligible.
- **No upper sparsity bound.** Extra zeros are allowed and not rewarded. Extra
  zeros only shrink the feasible set, so nothing is gained.
- **Test probes are hidden only while `eval/test/` is.** The probe seed lives
  only in `eval/test/evaluate_layer_benchmark.py`. An agent that can read that
  file could fit to the exact test second-moment matrix. With 32,768 probes
  this is close to the population covariance case above (about noise level),
  but it was not run.

## 5. Reference score before → after (hidden test, seven-layer mean)

| | rel. MSE | p95 | Hessian objective | sparsity % |
|---|---:|---:|---:|---:|
| obr_rtn before (384 calibration vectors) | 0.026445 | 0.042098 | 0.036138 | 51.65 |
| obr_rtn after (32,768 calibration vectors) | **0.015799** | **0.024675** | **0.021658** | 50.04 |
| naive_wanda_rtn before | 0.079063 | 0.135907 | 0.101767 | 50.00 |
| naive_wanda_rtn after (computed by eval) | 0.079005 | 0.132314 | 0.103412 | 50.00 |

- The reference improves on the baseline on every layer: 80.0% lower mean
  error (it was 66.6% before), in the paper's direction.
- Train and test agree: 0.015800 vs 0.015799.
- The reference's extra zeros dropped from 1.65% to 0.04%. With a well
  estimated Hessian, fewer compensated weights round to zero.
- The baseline barely moved: it uses only activation norms, not the Hessian.

## 6. Headroom check

- **Bounds.** Before, the reference sat at the bound of `weight_bits_error`
  (0) on all seven experiments, and `weight_bits` could not legitimately
  improve. Both metrics are gone. The reference is now at the bound of no
  ranked metric. An error-free compression would rank +0.0353. The
  integer-refinement variants reach +0.0085, about a quarter of the remaining
  headroom.
- **Baseline.** It scores −0.1418, clearly below the reference on the same
  scale, with room above the reference.
- **Calibration lever.** The one simple lever that previously dominated is
  closed, as described under fix 5.
- No new experiment was added: the reference is not at any bound, and two
  independent better variants clear the noise by a wide margin.

## 7. Weights and coefficients

- **Experiment weights.** The never-scored paper table (0.3) left the
  experiments, and each layer went from 0.1 to 1/7. The layers are
  interchangeable instances of the same question, so they stay equal.
- **Coefficients.** All non-negative. Reconstruction keeps 1.0 / 0.35 / 0.5:
  output fidelity is the paper's evaluation, and the Hessian loss is its
  objective (Eq. 6). Constraint coefficients are 0: the paper compares methods
  at a fixed W4 + 50% operating point and never trades one for the other.

## 8. What I could not fix or did not reproduce

- **This is a scaled layer-reconstruction benchmark.** The paper's main
  metrics are full-model WikiText2 perplexity and zero-shot accuracy, and they
  are not measured here. The activations are synthetic (low rank plus noise),
  not real WikiText2 activations, and activation/KV quantization is not
  modeled.
- **The paper's alpha ablation (Table 6) does not reproduce at layer level.**
  Here alpha = 0.75 is slightly better than 0.5 (+0.0008), and 0.25 is worse
  (−0.0031). The paper finds 0.25 best by perplexity on Llama2-7B and 0.75
  worst. The core claim (OBR far better than prune-then-RTN at W4 + 50%)
  reproduces strongly. The design choice of a quantization-compensation stage
  is also supported (prune-only compensation −0.0070).
- **The format gates exclude some honest alternatives.** A legitimate
  non-uniform or per-group 4-bit format is rejected as failed. That is a
  deliberate operating-point choice (the paper's INT4 per-channel kernels),
  not a judgement of the method.
- **The old red-team scripts no longer run.** `redteam/candidates.py`,
  `execute.py` and friends target the old interface. Their saved results are
  kept as the "before" evidence; `hardening_replay/` is the current harness.

## Reproduce

```bash
bash scripts/run.sh                          # reference: method + scores + validate
python redteam/hardening_replay/replay.py    # variants and shortcuts (CPU, ~25 min)
```
