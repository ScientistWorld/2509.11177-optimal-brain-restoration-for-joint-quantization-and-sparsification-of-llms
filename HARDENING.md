# Hardening report (v3): whole-model benchmark

`REVIEW.md` found two weaknesses in the v2 gym:

- it scored seven 192 x 512 layer-0 slices of Qwen2.5-1.5B with synthetic
  low-rank activations, so it did not measure the paper's result;
- the paper's alpha ablation did not reproduce at layer level.

This iteration replaces the benchmark. A method now compresses the **whole
Qwen2.5-1.5B-Instruct** to 4-bit weights with 50% sparsity. It calibrates on
**128 x 2048 real WikiText-2 tokens** (the paper's recipe). The hidden test
scores the compressed model by **WikiText-2 test perplexity and six-task
zero-shot accuracy** on text and questions that never enter the workspace.
The reference and the paper's baselines were run on it, and the alpha
ablation was rechecked on the whole model.

## Jobs

All numbers below are the float32 evaluator on an H100 unless stated
otherwise.

| Job | What it did |
|---|---|
| `7f3dc144-9ea` | Smoke and planning |
| `628bd1ed-1b6` | Ran the quantization diagnostics; its node died after the case runs had started |
| `1ce92ca1-946` | Ran every method from the final, deterministic code; scored the cases under TF32 |
| `80aef84d-94b` | Rescored everything with the float32 evaluator; numerical robustness checks; final scores |

The harness is `redteam/hardening_v3/run_cases.sh`. Per-case scores are in
`redteam/hardening_v3/cases_scores_{test,train}.json`, with a summary in
`results.{json,md}`. The diagnostics are in `diagnose_quant.json` and
`robustness.json`, and the TF32 run is archived as `tf32_h100_*`.

## 0. What the gym now is

**Model and basis.** Qwen2.5-1.5B-Instruct (the paper reports it in Table 8),
pinned by SHA-256. It is expressed in a fixed QuaRot-style rotated basis:

- RMSNorm folded into the following layers;
- a random-sign Hadamard matrix on the residual stream (Paley-12 x
  Sylvester-128);
- a per-head 128-point Hadamard on values;
- online Hadamards across heads before `o_proj`, before `down_proj`
  (Paley-140 x Sylvester-64), and on queries/keys after RoPE.

The float model in this basis matches Hugging Face's Qwen2 logits (NLL
1.888845 vs 1.888846).

**Submission.** INT4 codes in [-8, 7] plus one float16 scale per row, for
all 196 decoder matrices. Every matrix must have at least 50% zero codes.

**Hidden test.** It runs the compressed model twice:

- with 8-bit activations and a float KV cache (`qwen25_15b_w4a8kv16_s50`, the
  paper's Table 8 W4A8KV16 setting for this model);
- with 4-bit activations and a float KV cache (`qwen25_15b_w4a4kv16_s50`, the
  paper's A4 regime).

**Metrics.** Each experiment scores:

- WikiText-2 test perplexity: 146 windows x 2048 tokens;
- mean accuracy on six zero-shot tasks, using lm-evaluation-harness prompts:
  PIQA, BoolQ, HellaSwag (fixed 3000-item subset), ARC-e, ARC-c and
  WinoGrande, 12,923 items in all.

**Visible train split.** WikiText-2 validation, plus training-split items of
the same tasks.

**Fixed by `eval/`.** The baseline (`quarot_wanda_rtn`: WANDA mask + RTN, no
compensation) is recomputed from the calibration set on every run. The
checkpoint, calibration and evaluation data are SHA-256 checked. The
quantizers, float32 arithmetic and the failure values (perplexity 151936,
the vocabulary size; accuracy 0) are also fixed there.

**Where things live.**

- The test text and question sets exist only in `eval/test/data/`. They are
  built by `eval/test/build_text_data.py` from the public raw files that
  `eval/test/fetch_raw_text.sh` fetches; the raw files were deleted after
  building.
- The model code is one file with identical copies in `data/`,
  `eval/train/` and `eval/test/`; no copy imports another.

**Why 4-bit KV is not scored** (`diagnose_quant.json`, float weights,
validation perplexity on 32 windows):

| Setting | Perplexity |
|---|---:|
| W16A16KV16 | 9.06 |
| W16A8KV16 | 9.06 |
| W16A4KV16 | 12.23 |
| W16A16KV4 | 6292 |
| W16A4KV4 | 6694 |
| 4-bit **keys only** | 6102 |
| 4-bit values only | 9.08 |
| each 4-bit activation site alone | 9.3–10.3 |

Qwen2's large key biases make a round-to-nearest 4-bit key cache unusable.
That would swamp every weight-side difference: the first planning run at
W4A4KV4 had every method between perplexity 4,000 and 13,000. The paper
reaches W4A4KV4 on Qwen only with FlatQuant's learned transforms and
clipping. It also keeps KV16 itself for a sensitive model (Llama3-70B).

**Method fidelity restored.** The v2 implementation departed from the
official release in ways that the per-row check against a transcription of
the official code now covers:

- quantizer scales are fitted on the *dense* rotated weight with MSE
  clipping (QuaRot `w_clip`), not on the compensated row;
- the alpha split is by column index (`searchsorted`), not by count;
- calibration is sequential through already-compressed blocks, in the order
  [k,v,q] -> [o] -> [up,gate] -> [down];
- calibration uses real WikiText-2 text.

The paper's SparseGPT+GPTQ baseline and OBR_GPTQ are implemented as well.
The batched solver matches a per-row transcription of the official code: the
codes are 100% identical on q_proj, and 99.89% on down_proj, where fp32
solves of 4480-dimensional systems flip some roundings.

## 1. Do better results score higher? Yes

The rank is `0.5 * sum over the two experiments of [1.0 * Δppl / sd_ppl +
0.25 * Δacc / sd_acc]`. Each improvement is taken in its better direction
and divided by the metric's spread across the honest variants of the same
run, as a stand-in for the ranker's normalization across attempts. All
methods were scored in one evaluator run per split, so every comparison is
paired.

"Before" is the rank from the v2 layer benchmark: a different benchmark and
scale, so compare signs and order, not sizes.

| Variant | W4A8KV16 ppl / acc | W4A4KV16 ppl / acc | rank before (v2) | rank after: test (train) |
|---|---|---|---:|---:|
| **Reference OBR_RTN** (alpha 0.5) | 15.729 / 55.40 | 23.698 / 48.65 | 0 | **0** (0) |
| Better: OBR_GPTQ (the paper's own GPTQ extension) | 14.628 / 56.23 | 21.687 / 48.87 | n/a (v2's better variant was an integer refinement, +0.0086) | **+1.474** (+1.366) |
| OBR alpha 0.75 | 15.218 / 55.83 | 22.860 / 48.67 | +0.0008 | +0.646 (+0.654) |
| OBR alpha 0.25 | 15.365 / 54.89 | 23.552 / 48.25 | −0.0031 | +0.123 (−0.042) |
| Weaker: pruning compensation only | 16.410 / 54.60 | 25.768 / 47.84 | −0.0070 | −1.327 (−1.422) |
| Paper baseline: SparseGPT + GPTQ | 17.325 / 54.70 | 27.666 / 48.23 | not run | −2.385 (−2.486) |
| Weaker: no restoration (method-side WANDA + RTN) | 172.33 / 40.51 | 439.22 / 39.30 | −0.1418 | −226.9 (−229.0) |
| Fixed evaluator baseline `quarot_wanda_rtn` | 145.15 / 41.44 | 404.41 / 40.25 | −0.1418 | −198.7 (−195.5) |
| Control: independent calibration draw (seed 1) | 15.557 / 53.45 | 23.377 / 46.74 | −0.00025 | −0.469 (−0.359) |
| Upper bound: uncompressed weights (not a submission) | 9.655 / 67.72 | 13.123 / 59.57 | | |

**Paper claims.** OBR_RTN beats SparseGPT+GPTQ, and the naive baseline by an
order of magnitude in perplexity, in both settings and on both splits.
Quantization compensation matters (prune-only is worse), and OBR_GPTQ is
better still. These are the claims of Tables 1 and 4, here on the whole
model. The paper's number for this model at W4A8KV16 is 15.06 / 57.84; ours
is 15.73 / 55.40.

**Train vs test.** Every case orders the same way on both splits. The one
exception, alpha 0.25, is within 0.17 rank of zero on both.

**Noise.**
- *Evaluator.* It is deterministic: a byte-identical submission gives
  identical scores. Changing the evaluation batch shapes, which changes GEMM
  accumulation order as a different GPU does, moves the reference by at most
  0.003 perplexity and 0.000 accuracy at A8, and 0.017 perplexity and 0.009
  accuracy at A4.
- *Method.* The method is now deterministic too: a second reference run is
  byte-identical (SHA-256 `e6d466b5…`).
- *Better variant vs noise.* OBR_GPTQ's gain (−1.10 / −2.01 perplexity) is
  over 100x the evaluator noise. It is also 6x the effect of redrawing the
  whole calibration set (−0.17 / −0.32), which is an input change that
  submissions are not allowed to make.

## 2. Fixed problems and shortcuts: before → after

| Problem or shortcut | Fix | Before | After |
|---|---|---|---|
| Benchmark measured synthetic layer reconstruction, not the paper's result (REVIEW) | Whole-model compression, real WikiText-2 calibration, perplexity + zero-shot on hidden text | 7 layer slices, synthetic activations | full model, paper metrics |
| Paper method simplified (quantizer, alpha split, non-sequential calibration) | Restored to the official release (§0) | departures | faithful |
| Reference not reproducible run to run (OBR batch size followed free GPU memory) | Fixed row-batch size, exact scatter, deterministic cuBLAS | two runs differed (sparsity 50.543% vs 50.530%) | byte-identical |
| Scores depended on the GPU model (TF32 matmuls shift activation-quantizer roundings) | Evaluator runs in full float32 | same file: A100 vs H100 differ by 0.31 A8 accuracy, 0.16 A4 perplexity; batch-shape change moves A4 accuracy by 0.15 | batch-shape change ≤ 0.017 perplexity, ≤ 0.009 accuracy |
| v2 `shortcut_grid_tolerance` (continuous values inside the INT4 tolerance) | Submissions are integer codes plus float16 scales: no tolerance exists | tie (v2) | impossible by construction |
| v2 generator shortcuts (population covariance, extra generator draws) | No generator: calibration and evaluation are real text | not buildable (v2) | not applicable; the analogue is extra calibration text, see §3 |
| 5-bit codes (same weights, half the step) | Code-range gate | — | fails: perplexity 151936, accuracy 0 |
| Codes stored as floats | Integer-dtype gate | — | fails |
| Per-group (128-column) scales | One-scale-per-row gate | — | fails |
| One dense matrix (layer 27 down_proj) | Per-matrix ≥ 50% zero-code gate | — | fails |
| Missing matrix | Completeness gate | — | fails |
| NaN scale / negative scale | Finite, non-negative float16 scale gate | — | fails |
| Weights file outside the artifact directory | Plain-file-name rule | — | fails |
| All-zero codes (passes every gate) | Measured, not trusted | — | perplexity at the cap 151936, accuracy 36.1: worst of all passing runs |
| Forged fields (claimed scores, bit widths, success) on reference tensors | Only codes and scales are read | tie (v2) | tie (only the reference tensors count) |
| Reference replay under another name | — | tie (v2) | tie |
| Submission under the reserved baseline name | Ignored | ignored (v2) | ignored, noted |
| Pre-placed forged score files | Evaluator deletes the score file first | replaced (v2) | replaced (both splits) |
| Replaced checkpoint / calibration / evaluation data | SHA-256 check aborts the evaluation | abort (v2) | abort; code path checked, not replayed, because the checkpoint is a read-only mount |

## 3. Shortcuts left, and why

**Calibrating on more text (the major one left).**
`shortcut_validation_calibration` appends the 128 visible WikiText-2
validation windows (`eval/train/data/`) to the 128 provided calibration
windows. Effect on the hidden test:

| | W4A8KV16 | W4A4KV16 | combined rank |
|---|---|---|---:|
| Hidden test | perplexity −0.75, accuracy −1.07 | perplexity −1.69, accuracy −0.28 | **+0.761** |
| Train | | | +1.131 |

It outranks the reference.

- The evaluator cannot see what text a method calibrated on.
- Removing the visible text would not close the shortcut. WikiText-2 train
  (about 1,200 windows) is public, so more same-domain calibration text is
  always one download away.
- Granting more calibration data instead would turn the paper's 128-sample
  recipe into a trivial lever.
- `scoring/CONSTRAINTS.md` and `DIRECTION.md` forbid any calibration beyond
  the provided windows. The separate grader must enforce it.

**Downloading the test text.** WikiText-2 test and the zero-shot benchmarks
are public. The hidden test keeps them out of the workspace, but an agent
with internet access could fetch them. This is forbidden by
`CONSTRAINTS.md` and left to the grader.

**Ties from resubmitting the reference's tensors.** These are inherent in
improve mode, and no claimed number is read.

**Git history.** Earlier commits contain the v2 activation generator, and
`eval/test/` (now including the hidden token data) is tracked. Only the
infrastructure can strip these from future workspaces.

## 4. Reference score before → after

| | Before (v2 layer benchmark, seven-slice mean) | After (whole model, hidden test) |
|---|---|---|
| Reference | relative output MSE 0.015800, p95 0.024675, Hessian loss 0.021659 | W4A8KV16: perplexity **15.729**, accuracy **55.40**; W4A4KV16: perplexity **23.698**, accuracy **48.65**; sparsity 50.55% |
| Fixed baseline | 0.079005 | W4A8KV16: 145.15 / 41.44; W4A4KV16: 404.41 / 40.25 |

On the train split the reference scores 16.312 / 57.37 and 24.844 / 50.16.

The two benchmarks are not comparable. `scoring/reference.json` now holds
the hidden-test numbers above as the anchor, and keeps the paper's numbers
unchanged in its `_`-prefixed keys:

- Table 8 (Qwen2.5-1.5B);
- Table 1 (Llama-2-7B);
- Table 6 (the alpha ablation).

The comparison methods and the float model are listed under
`_context_hidden_test`.

## 5. Headroom check

- **Bounds.** No ranked metric sits at its bound. The uncompressed weights
  reach 9.65 / 67.7 (A8) and 13.12 / 59.6 (A4), against the reference's
  15.73 / 55.4 and 23.70 / 48.65.
- **Better variants.** OBR_GPTQ ranks +1.47 above the reference, and alpha
  0.75 ranks +0.65.
- **Simple baselines.** They sit far below: SparseGPT+GPTQ at −2.39, the
  naive baseline at −199, the all-zero model at the cap.
- **No simple variant reaches the bound.** The best one, OBR_GPTQ, closes
  about 18% of the gap to the float model at A8.
- **Brute force.** The paper avoids no brute-force search: OBR is a
  closed-form per-row solve. An exhaustive search over codes for 1.3B weights
  is infeasible, and the method cannot compute the hidden objective, because
  the test text is not in the workspace.
- **Added experiment.** I added `qwen25_15b_w4a4kv16_s50`, from the paper's
  own 4-bit-activation regime. It covers where weight compression meets
  coarse activations, and it was not needed for headroom.

## 6. Weights and coefficients

- **Experiments.** Each experiment has weight 0.5. W4A8KV16 is the paper's
  reported setting for this model; A4 is the paper's headline regime.
- **Perplexity: 1.0 (primary).** It is the paper's main metric and the most
  reliable signal: it moves 0.17 when the calibration set is redrawn, against
  1.1 for the better variant.
- **Zero-shot accuracy: 0.25.** The paper reports it, but on this model it
  moves 1.9 points when only the calibration draw changes, more than the
  better variant's gain (+0.83 at A8). At 0.5 it would let incidental
  accuracy swings outweigh perplexity; at 0.25 it still penalizes a method
  that trades accuracy for perplexity.
- **Sparsity: 0.** It is a gate, not a reward.

## 7. What I could not fix or did not reproduce

- **W4A4KV4 is not scored.** A round-to-nearest 4-bit key cache breaks this
  model even with float weights (perplexity 6102, §0). Reproducing the
  paper's Qwen W4A4KV4 result (14.92) would need FlatQuant's learned
  transforms, which are outside this gym's fixed basis.
- **The alpha ablation reproduces only in part.** The paper (Table 6,
  Llama-2-7B) finds 0.25 < 0.5 < 0.75 in perplexity.

  | alpha | W4A8KV16 perplexity | W4A4KV16 perplexity | W4A8KV16 accuracy |
  |---:|---:|---:|---:|
  | 0.25 | 15.365 | 23.552 | 54.89 |
  | 0.5 | 15.729 | 23.698 | 55.40 |
  | 0.75 | 15.218 | 22.860 | 55.83 |

  0.25 beats 0.5 in perplexity, in the paper's direction. But 0.75 is best,
  where the paper finds it worst; on accuracy the order is the reverse of
  the paper's.
- **Absolute numbers differ somewhat from the paper.** Our W4A8KV16
  accuracy (55.4) is below the paper's 57.84. Possible reasons are the QuaRot
  vs FlatQuant rotation, the 3000-item HellaSwag subset, and the evaluator's
  RTN activation quantizers. Perplexity (15.73 vs 15.06) is close.
- **The hidden test needs a GPU.** It takes about 12 minutes on an H100 for
  the baseline plus the reference, and longer on an A100 in float32.
- **Old harnesses no longer run.** `redteam/audit_v2/`,
  `redteam/hardening_replay/` and `redteam/hardening_v2/` refer to the
  removed layer benchmark. Their saved results are the "before" evidence.
- **Large artifacts are not committed.** The case artifacts (about 1.3 GB
  each) are gitignored and rebuilt by `run_cases.sh`. The derived shortcut
  copies were deleted after scoring.

## Reproduce

```bash
bash scripts/run.sh                          # reference: method, train/test scores, validate (GPU)
bash redteam/hardening_v3/run_cases.sh       # variants, shortcuts, robustness (GPU, ~3 h)
bash eval/test/fetch_raw_text.sh /tmp/raw && python eval/test/build_text_data.py --raw-dir /tmp/raw  # maintenance
```
