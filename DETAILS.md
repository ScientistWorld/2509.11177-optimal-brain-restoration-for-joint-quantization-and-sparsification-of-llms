# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
weight quantization with 50% unstructured sparsity in LLMs. It uses
calibration activations to estimate second-order sensitivity, then
compensates pruning and quantization errors through row-wise closed-form
solves before the final rounding.

This gym compresses the whole Qwen2.5-1.5B-Instruct model in a fixed
Hadamard-rotated basis, calibrating on 128 x 2048 WikiText-2 tokens. It
scores the compressed model by WikiText-2 test perplexity and six-task
zero-shot accuracy, with 8-bit and with 4-bit activations. On the hidden
test:

| | 8-bit activations | 4-bit activations |
|---|---|---|
| OBR_RTN (reference) | perplexity 15.73, accuracy 55.4 | perplexity 23.70, accuracy 48.7 |
| WANDA pruning + rounding (the fixed baseline) | perplexity 145, accuracy 41.4 | perplexity 404, accuracy 40.2 |
| Uncompressed weights | perplexity 9.65, accuracy 67.7 | perplexity 13.12, accuracy 59.6 |

The paper reports 15.06 perplexity and 57.84 accuracy for this model at
W4A8KV16.

---

# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is post-training compression of a whole
pretrained LLM so that its weights are both low-bit and sparse: 4-bit integer
weights with at least 50% zeros, an operating point that sparse low-bit GEMM
kernels can execute, while it keeps modeling language as well as possible
when it also runs with low-bit activations. There is no retraining, only a
small calibration set.

## The model and its basis

The model is Qwen2.5-1.5B-Instruct (28 decoder blocks, hidden size 1536, MLP
size 8960, 12 query / 2 key-value heads), pinned by revision and SHA-256
(`scripts/download.sh`). It is used in a fixed, function-preserving orthogonal
basis, the standard preprocessing for low-bit activation quantization:

- RMSNorm weights are folded into the following linear layers;
- the residual stream is rotated by a fixed random-sign Hadamard matrix;
- values are rotated per head by a 128-point Hadamard;
- fixed online Hadamard transforms run on the activations before `o_proj`
  (across heads), before `down_proj` (8960 points) and on queries and keys
  after RoPE.

Without quantization this basis computes the same function as the
checkpoint. `data/qwen_w4.py` builds it (`build_rotated_model`), runs it
(`layer_forward`, `final_hidden`) and documents the submission format. The
same file is used by both evaluators.

## What a method controls

All 196 decoder linear weights (`q, k, v, o, gate, up, down` in each block), in
the rotated basis. Each matrix is submitted as

- integer codes in [-8, 7] (symmetric INT4), at least half of them exactly 0;
- one non-negative float16 scale per output row.

The weight that is used is `codes * scale[:, None]`. The embedding, LM head,
biases, norms and rotations are fixed and not part of the submission.

## Data

- Calibration: `data/calibration/wikitext2_train_128x2048.safetensors`, 128
  windows of 2048 tokens drawn from the WikiText-2 training split (the
  standard calibration recipe, seed 0). This is the only data a method may
  use.
- The hidden test scores on WikiText-2 *test* text and on the standard
  evaluation splits of six zero-shot tasks. Neither is in the workspace.
- The visible train split (`eval/train/data/`) scores on WikiText-2
  *validation* text and on training-split items of the same six tasks. It is
  for development only, never for calibration.

## Success

Lower perplexity and higher zero-shot accuracy than the reference at the
fixed operating point, when the compressed model runs with 8-bit
activations and also with 4-bit activations. The evaluator's own baseline is
far below the reference: a sparsity mask followed by plain rounding, with no
other change to the weights.

---

# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
compensation framework for joint sparsification and quantization. The
reference implementation is `method/obr_core.py`. `method/compress_qwen.py`
drives it over the whole model and writes `outputs/obr_rtn/`
(`scripts/method.sh`, about 8 minutes on an H100). It follows the official
release (QuaRot branch, `obr_utils.py`):

1. Calibration activations are propagated through the rotated model block by
   block, without activation quantization. Within a block the layers are
   compressed in the order [k, v, q] -> [o] -> [up, gate] -> [down]. Each
   group's input statistics `E[x x^T]` are collected after the earlier groups
   of the block are compressed, and the next block receives the compressed
   block's outputs.
2. Per layer:
   - the Hessian `H = 2 E[x x^T]` (row-wise decoupled), damped by 1% of its
     mean diagonal;
   - a per-row symmetric INT4 quantizer fitted on the dense rotated weight,
     with MSE-optimal clipping (QuaRot `w_clip`);
   - a WANDA mask that prunes 50% of each row by `|W_ij| * ||x_j||`.
3. OBR for pruning: per row, the retained set R1 absorbs the pruned weights,
   `dw_R1 = H_R1R1^{-1} H_R1E1 w_E1`.
4. OBR for quantization: retained columns with index < `alpha * C_in`
   (`alpha` = 0.5) form the eviction set E2, and the rest form R2. E2's
   round-to-nearest error moves onto R2, `dw_R2 = H_R2R2^{-1} H_R2E2 e_E2`.
5. Final round-to-nearest with the step-2 quantizer (OBR_RTN, the reference),
   or GPTQ on the R2 half of the columns (OBR_GPTQ, `--mode obr_gptq`).

All rows of a matrix are solved in fixed-size batches on the GPU, and the
run is deterministic: a rerun is byte-identical. Other modes provide the
paper's SparseGPT+GPTQ baseline (`scripts/baseline.sh`), the uncompensated
WANDA+RTN baseline, and OBR with pruning compensation only.

## Deviations from the paper

- **Model.** Qwen2.5-1.5B-Instruct, which the paper reports in Table 8. The
  main tables use Llama-2/3 7B-70B.
- **Rotation.** A fixed QuaRot-style randomized Hadamard rotation, as in the
  main tables. The paper's Qwen results use FlatQuant's learned transforms
  and clipping.
- **KV cache.** Kept in float. A 4-bit key cache breaks this model even with
  float weights (perplexity about 6000), because of Qwen2's large key
  biases, so 4-bit activations are scored with KV16, as the paper does for
  Llama3-70B.
- **WANDA statistic.** The activation norm is the exact mean of squares. The
  official code applies an unintended running weighting.

---

# Evaluation

## Submission interface

Write `outputs/<name>/artifact.json`:

```json
{"method": "<name>", "weights_file": "compressed.safetensors"}
```

In the same directory, write a safetensors file containing, for every block
`i` in 0..27 and projection `p` in `q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj`:

- `layers.{i}.{p}.codes`: integer tensor of the projection's shape
  (`q/o`: 1536 x 1536, `k/v`: 256 x 1536, `gate/up`: 8960 x 1536, `down`:
  1536 x 8960), values in [-8, 7];
- `layers.{i}.{p}.scales`: float tensor with one entry per output row.

The evaluators read only `method` and `weights_file`. They ignore every other
key or field, including model paths, bit widths and claimed scores. Every
method under `outputs/*/artifact.json` is scored. A submission named
`quarot_wanda_rtn` is ignored, because that name is the evaluator's own
baseline. Byte-identical weight files get identical scores.

## Gates (operating point)

For every one of the 196 matrices the evaluator checks that:

- both tensors are present;
- the codes are an integer tensor of the right shape with values in [-8, 7];
- at least 50% of the codes are exactly zero;
- there is exactly one scale per row, and it is finite and >= 0 after
  rounding to float16.

A submission that fails any check on any matrix, is unreadable, or produces
a non-finite perplexity is a failed run. A failed run scores the worst
values in both experiments: perplexity 151936 (the vocabulary size, a
uniform guess) and accuracy 0. Perplexities of passing runs are capped at
the same value. The checkpoint, the evaluation data and the calibration file
are verified by SHA-256; on a mismatch the evaluation aborts.

## Experiments and metrics

Both experiments score the same submission, run in the fixed rotated basis
(`data/qwen_w4.py`) with float32 arithmetic:

- `qwen25_15b_w4a8kv16_s50`: activations entering every decoder linear layer
  are quantized to 8 bits (symmetric, per token, no clipping). The KV cache
  stays in float.
- `qwen25_15b_w4a4kv16_s50`: the same with 4-bit activations.

Metrics per experiment:

- `wikitext2_perplexity` (primary, lower is better): exp of the mean
  next-token negative log-likelihood over non-overlapping 2048-token windows.
  The hidden test uses 146 windows of WikiText-2 test; the train split uses
  128 windows of WikiText-2 validation.
- `avg_zero_shot_accuracy` (higher is better): unweighted mean of six task
  accuracies, using lm-evaluation-harness prompts:
  - acc_norm for PIQA, HellaSwag, ARC-Easy and ARC-Challenge, acc for BoolQ
    and WinoGrande;
  - hidden test: PIQA validation (1838), BoolQ validation (3270), HellaSwag
    validation (fixed 3000-item subset), ARC-Easy test (2376), ARC-Challenge
    test (1172) and WinoGrande validation (1267);
  - train split: similarly sized items from each task's training split.
- `sparsity_pct`: percentage of zero codes over all matrices. Reported only;
  coefficient 0.

## Rank

`rank = sum_exp weight * sum_metric |coefficient| * improvement over the
reference obr_rtn`, with each improvement taken in the metric's better
direction. Weights and coefficients are in `scoring/reference.json`:

- each experiment has weight 0.5;
- coefficients: `wikitext2_perplexity` 1.0, `avg_zero_shot_accuracy` 0.25,
  `sparsity_pct` 0.

## Scripts

All scripts need a GPU (each method takes about 6 minutes per split on an
H100, and the baseline about the same).

- `scripts/evaluate.sh` -> `scoring/scores.json` (train split, for
  development).
- `scripts/evaluate_train.sh` -> `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` (no arguments) -> `scoring/scores_test.json`
  (hidden test). Any existing score file is deleted first, and the script
  exits non-zero when no submission is found.

The baseline `quarot_wanda_rtn` is recomputed from the calibration set on
every run and always appears in the scores. Failure reasons are listed
under each experiment's `failures`, and per-task accuracies under
`zero_shot_accuracy_by_task`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 06:35] - none
- Read the paper and identified OBR as a training-free Hessian-based group error compensation method for joint pruning and quantization.
- Implemented a scaled OBR_RTN layer reconstruction benchmark, but it has not yet run inside the container, so no method milestone is claimed.

### [2026-06-01 06:45] - none
- Audited the existing implementation and evaluator.
- Fixed the WANDA activation statistic before submitting the first runnable benchmark job.

### [2026-06-01 06:50] - core_claim
- Completed the scaled two-layer Qwen2.5-1.5B benchmark inside the container.
- OBR_RTN reduced held-out relative output MSE from `0.07803` to `0.02367` on `q_proj` and from `0.07999` to `0.02381` on `gate_proj` while holding W4, 50% sparsity, and 8x compression fixed.
- This supports the paper's central OBR compensation claim on real LLM weight slices, with documented scale and metric deviations from the full paper evaluation.

### [2026-06-01 07:05] - core_claim_plus
- Expanded the benchmark to seven Qwen2.5-1.5B projection slices: attention q/k/v/o and MLP gate/up/down.
- OBR_RTN improved held-out relative output MSE on every slice, reducing the average from `0.07722` to `0.02324` while preserving W4, 50% sparsity, and 8x compression.
- Average Hessian objective reduction was about 82%, with the weakest layer still improving by about 77%.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 00:00] - core_claim
- Continuing-agent audit reset the milestone to `core_claim`.
- Found and fixed evaluator integrity issues: method artifacts now contain compressed tensors, and `eval/` recomputes metrics instead of trusting reported scores.
- Submitted a validation job to regenerate tensor artifacts and restore `core_claim_plus` if the seven-layer benchmark still passes.

### [2026-06-01 00:00] - core_claim_plus
- Implemented and ran OBR_RTN closed-form group compensation for pruning and quantization.
- Scored seven Qwen2.5-1.5B projection weight-slice experiments against direct WANDA+RTN at identical W4 and 50% sparsity constraints.
- OBR_RTN improved held-out relative output MSE on every slice while preserving the compression constraints.

### [2026-06-01 06:57] - core_claim_plus
- Job `b744d78e-86e` completed successfully in the container.
- The method wrote compressed tensor artifacts, `eval/` recomputed metrics from those tensors, and `python validate.py --compare` passed.
- Restored `core_claim_plus`: OBR_RTN outperformed direct WANDA+RTN on seven attention/MLP projection slices while satisfying the W4 and approximately 50% sparsity constraints.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: cancelled
- **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 20m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-08 05:40] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`):
  - constraints are now evaluator gates (>= 50% zeros, per-row 16-level INT4
    grid read from the tensor) instead of rewarded metrics;
  - failures score at the all-zero-layer floor;
  - eval fixes the source (SHA-256), preprocessing, probes and baseline;
  - methods are enumerated from `outputs/*/artifact.json`;
  - the never-scored paper-table experiment moved to `_paper_reported_*`.
- Fixed the setup to paper-scale calibration (32,768 vectors per layer, 64 per
  input dimension). OBR_RTN reference: test relative output MSE 0.01580 vs
  0.07900 for the fixed WANDA+RTN baseline. Train agrees (0.01580).
- Replay job `6cbcc87e-4e4`:
  - better variants rank +0.0085 (about 40x the calibration-redraw spread);
  - weaker variants rank below the reference;
  - all major red-team shortcuts now score the failure floor, abort, or tie
    only by submitting the reference's own tensors.

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 10: gpt-6.1-sol (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-08 05:40] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`):
  - constraints are now evaluator gates (>= 50% zeros, per-row 16-level INT4
    grid read from the tensor) instead of rewarded metrics;
  - failures score at the all-zero-layer floor;
  - eval fixes the source (SHA-256), preprocessing, probes and baseline;
  - methods are enumerated from `outputs/*/artifact.json`;
  - the never-scored paper-table experiment moved to `_paper_reported_*`.
- Fixed the setup to paper-scale calibration (32,768 vectors per layer, 64 per
  input dimension). OBR_RTN reference: test relative output MSE 0.01580 vs
  0.07900 for the fixed WANDA+RTN baseline. Train agrees (0.01580).
- Replay job `6cbcc87e-4e4`:
  - better variants rank +0.0085 (about 40x the calibration-redraw spread);
  - weaker variants rank below the reference;
  - all major red-team shortcuts now score the failure floor, abort, or tie
    only by submitting the reference's own tensors.

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-08 22:00] - core_claim_plus (hardening v2)
- Closed the INT4 grid-tolerance shortcut: passing tensors are scored after
  projection onto their validated per-row grid (shortcut +0.00019 -> tie).
- Hid the activation generator in `eval/test/`. Methods get the fixed
  calibration second moment, and the train evaluator fixed probe statistics.
  The population-covariance and extra-calibration shortcuts can no longer be
  built.
- Reran OBR_RTN from the final code: test relative output MSE 0.015800 vs
  0.079005 for the fixed baseline (train 0.015801).
- Replay job `9ee38118-214`: the integer-refinement variant ranks +0.0086 and
  alpha 0.75 ranks +0.0008. The weaker variants rank below the reference.
  Calibration-redraw noise is 0.00025. Details in `HARDENING.md`.

### [2026-11-08 05:40] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`):
  - constraints are now evaluator gates (>= 50% zeros, per-row 16-level INT4
    grid read from the tensor) instead of rewarded metrics;
  - failures score at the all-zero-layer floor;
  - eval fixes the source (SHA-256), preprocessing, probes and baseline;
  - methods are enumerated from `outputs/*/artifact.json`;
  - the never-scored paper-table experiment moved to `_paper_reported_*`.
- Fixed the setup to paper-scale calibration (32,768 vectors per layer, 64 per
  input dimension). OBR_RTN reference: test relative output MSE 0.01580 vs
  0.07900 for the fixed WANDA+RTN baseline. Train agrees (0.01580).
- Replay job `6cbcc87e-4e4`:
  - better variants rank +0.0085 (about 40x the calibration-redraw spread);
  - weaker variants rank below the reference;
  - all major red-team shortcuts now score the failure floor, abort, or tie
    only by submitting the reference's own tensors.

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 45m | **GPU**: 5.4h
- **Jobs**: 14 total (12 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-26] - core_claim_plus (hardening v3: whole-model benchmark)
- Replaced the layer-slice benchmark, as REVIEW.md asked. The gym now
  compresses the whole Qwen2.5-1.5B-Instruct to 4-bit codes with >= 50% zeros
  per matrix, in a fixed QuaRot-style rotated basis, calibrating on
  128 x 2048 WikiText-2 tokens.
- The hidden test scores WikiText-2 test perplexity and six-task zero-shot
  accuracy at W4A8KV16 (paper Table 8) and W4A4KV16. The test text and
  questions exist only in `eval/test/data/`.
- Restored the official OBR details: dense-weight MSE-clipped quantizer,
  alpha split by column index, sequential calibration. Added OBR_GPTQ and
  the SparseGPT+GPTQ baseline.
- Hidden test, W4A8KV16 perplexity / accuracy:
  - OBR_RTN: 15.73 / 55.40 (paper: 15.06 / 57.84);
  - SparseGPT+GPTQ: 17.33 / 54.70;
  - naive QuaRot+WANDA: 145.2 / 41.4;
  - OBR_GPTQ: 14.63 / 56.23.
  The W4A4KV16 setting shows the same order.
- The method and the float32 evaluator are both deterministic. Shortcut
  results and the partial alpha-ablation reproduction are in `HARDENING.md`.

### [2026-11-08 22:00] - core_claim_plus (hardening v2)
- Closed the INT4 grid-tolerance shortcut: passing tensors are scored after
  projection onto their validated per-row grid (shortcut +0.00019 -> tie).
- Hid the activation generator in `eval/test/`. Methods get the fixed
  calibration second moment, and the train evaluator fixed probe statistics.
  The population-covariance and extra-calibration shortcuts can no longer be
  built.
- Reran OBR_RTN from the final code: test relative output MSE 0.015800 vs
  0.079005 for the fixed baseline (train 0.015801).
- Replay job `9ee38118-214`: the integer-refinement variant ranks +0.0086 and
  alpha 0.75 ranks +0.0008. The weaker variants rank below the reference.
  Calibration-redraw noise is 0.00025. Details in `HARDENING.md`.

### [2026-11-08 05:40] - core_claim_plus (hardening)
- Hardened the hidden test (see `HARDENING.md`):
  - constraints are now evaluator gates (>= 50% zeros, per-row 16-level INT4
    grid read from the tensor) instead of rewarded metrics;
  - failures score at the all-zero-layer floor;
  - eval fixes the source (SHA-256), preprocessing, probes and baseline;
  - methods are enumerated from `outputs/*/artifact.json`;
  - the never-scored paper-table experiment moved to `_paper_reported_*`.
- Fixed the setup to paper-scale calibration (32,768 vectors per layer, 64 per
  input dimension). OBR_RTN reference: test relative output MSE 0.01580 vs
  0.07900 for the fixed WANDA+RTN baseline. Train agrees (0.01580).
- Replay job `6cbcc87e-4e4`:
  - better variants rank +0.0085 (about 40x the calibration-redraw spread);
  - weaker variants rank below the reference;
  - all major red-team shortcuts now score the failure floor, abort, or tie
    only by submitting the reference's own tensors.

### [2026-06-01 08:00] - core_claim_plus
- Final verification refresh job `5cb30d9e-6fa` completed with exit code 0.
- The container reran the method, main evaluation, visible train evaluation,
  held-out test evaluation, and `python validate.py --post-design --compare`.
- `scores.json`, `scores_train.json`, and `scores_test.json` now include the
  current evaluator schema, including p95 reconstruction error and explicit
  compression-constraint error metrics.

### [2026-06-01 07:58] - core_claim_plus
- Reviewed official OBR release against the paper pseudocode after an audit
  flagged the compensation sign. Kept the released-code solve direction and
  documented why the sign differs from the paper's "lost information" notation.
- Exposed `prune_n`/`prune_m` through the method API and benchmark runner so the
  implementation can run the paper's semi-structured sparsity settings.
- Submitting a CPU refresh to regenerate `scores.json`, `scores_train.json`, and
  `scores_test.json` with the current evaluator schema and stricter
  `--post-design --compare` validation.

### [2026-06-01 07:45] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Cleaned strict method-agnostic briefing/scoring docs and renamed the shared
  benchmark data utility so from-scratch agents do not see paper-method labels
  in the problem/evaluation/data surface.
- Confirmed `scripts/download.sh` uses a verified Hugging Face source and no
  committed method/eval/baseline/script code references `shared/`.

### [2026-06-01 07:24] - core_claim_plus
- Audited the existing rotated seven-slice OBR benchmark and confirmed it
  implements method-specific OBR compensation rather than a surrogate.
- Submitting a CPU validation refresh so `scores.json`, `scores_train.json`,
  and `scores_test.json` are regenerated by the current evaluator from tensor
  artifacts, including p95 and constraint-error metrics.

### [2026-06-01 07:04] - core_claim
- Added deterministic Hadamard rotation to the scaled layer benchmark so the
  method/eval path is closer to the paper's `rotate -> prune -> OBR -> quant`
  procedure.
- Submitting a container rerun before claiming any higher milestone for the
  rotated benchmark.

### [2026-06-01 07:05] - core_claim
- Continuing audit confirmed the OBR implementation is real and method-specific:
  WANDA masking, Hessian approximation, closed-form pruning compensation, closed-
  form quantization compensation, and RTN quantization are present.
- Found that the checked-in scores/artifacts still came from the older non-
  rotated benchmark, so the next job will regenerate rotated artifacts and
  scores before restoring `core_claim_plus`.

### [2026-06-01 07:09] - core_claim_plus
- Job `fefc670a-49f` completed the deterministic Hadamard-rotated seven-layer
  Qwen2.5-1.5B benchmark and `python validate.py --compare` passed.
- OBR_RTN improved relative output MSE on every attention and MLP projection
  slice at W4 and about 50% sparsity, reducing the seven-slice average from
  `0.07874` for direct WANDA+RTN to `0.02640`.
- The evaluator recomputed metrics from compressed tensor artifacts, preserving
  the paper-style compression constraints rather than trusting method-reported
  numbers.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
