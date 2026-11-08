# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
quantization with 50% sparsity in LLM linear layers. It uses calibration
activations to estimate second-order sensitivity, then compensates pruning and
quantization errors through row-wise closed-form solves before final
quantization.

This reproduction packages a scaled but method-faithful benchmark on seven real
Qwen2.5-1.5B-Instruct projection weight slices. At a fixed operating point
(per-row 4-bit grid, at least 50% zeros, enforced by the evaluator), OBR_RTN
lowers held-out relative output error from 0.079 for direct WANDA pruning plus
RTN quantization to 0.0158, averaged over the seven layers.

---

# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is to compress pretrained transformer linear
weights so they are both low-bit and sparse (4-bit weights with at least 50%
zeros, an operating point that sparse low-bit GEMM kernels can execute) while
preserving the layer behavior that downstream language modeling depends on.
This is a post-training problem: no retraining, only a calibration set.

The benchmark uses seven real weight matrices from Qwen2.5-1.5B-Instruct layer
0 (attention q/k/v/o and MLP gate/up/down projections), each cut to a fixed
192 x 512 block. `data/layer_benchmark.py` provides, per layer:

- the fixed source weight slice (read from the pinned checkpoint fetched by
  `scripts/download.sh`),
- a fixed orthogonal preprocessing (random-sign Walsh-Hadamard transform)
  applied to both weights and activations; the evaluator scores the
  compressed weight in this preprocessed basis,
- the fixed calibration set: 32,768 activation vectors per layer (64 per
  input dimension), provided as its second-moment matrix `E[x x^T]`
  (512 x 512, preprocessed basis; `calibration_second_moment(i)` or
  `benchmark_layer(i).calibration_moment`). The layer-output squared error
  that the benchmark measures depends on the activations only through this
  matrix, so it holds all the calibration information that error can use.
  Raw vectors and the generating distribution are not provided.

A method must write compressed weight tensors (one per layer) that satisfy the
operating point:

- every row is `s_r * k` with a per-row float scale `s_r` and integer codes `k`
  spanning at most 16 consecutive levels that include 0 (signed or zero-point
  INT4 with one scale per output row); store the dequantized values as float32,
- at least 50% of the entries of each 192 x 512 tensor are exactly zero.

Success means lower held-out layer-output reconstruction error than the
provided simple compression baseline at that operating point. Held-out
evaluation activations are independent draws from the same distribution as the
calibration set; only the hidden evaluator produces them. The visible train
evaluator scores on a separate fixed probe set of the same size.

---

# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
post-compression compensation method for joint sparsification and quantization.
For each linear layer, it estimates a Hessian/Fisher matrix `H = 2XX^T` from
calibration activations, decouples the objective row-wise, and transfers errors
from compressed entries to retained entries with a closed-form group solve
`dw_R = -H_RR^{-1} H_RE e_E`.

For each weight row, OBR first applies a pruning mask (WANDA by default). The
evicted entries are zeroed, and their lost contribution is compensated on the
retained entries by solving the Hessian subproblem. The retained set is then
split by a fixed ratio `alpha` (0.5): the round-to-nearest error of the first
group is compensated onto the second group by another Hessian subproblem.
Finally the compensated sparse matrix is quantized with per-row symmetric 4-bit
RTN (OBR_RTN).

Implementation: `method/obr_core.py` (`obr_rtn_compress`), driven by
`method/run_layer_benchmark.py`, which writes `outputs/layer_benchmark/`.
The paper evaluates full LLMs with Hadamard-rotated weights, 128 x 2048
WikiText2 calibration tokens, W4A4KV4 quantization and 50% sparsity. This
workspace applies the same weight-side steps (rotate, WANDA mask, OBR pruning
compensation, OBR quantization compensation, RTN) to seven 192 x 512
Qwen2.5-1.5B-Instruct layer slices, with 32,768 calibration activations per
layer. That is 64 per input dimension, the paper's tokens-per-dimension ratio.
The calibration set is supplied as its second moment `S = X^T X / n`, which is
all OBR uses: `H = 2S` (plus 1% mean-diagonal damping) and the WANDA score
`|W_ij| * sqrt(S_jj)`.
The paper's activation and KV-cache quantization and its full-model
perplexity and zero-shot evaluation are outside this scaled benchmark.

---

# Evaluation

## Submission interface

Write `outputs/<name>/artifact.json` (the reference uses
`outputs/layer_benchmark/`) plus a safetensors file in the same directory:

```json
{
  "weights_file": "compressed_weights.safetensors",
  "experiments": {
    "qwen25_15b_layer_reconstruction_q_proj": {
      "methods": {"my_method": {"weight_key": "q_proj.my_method.weight"}}
    }
  }
}
```

Each `weight_key` names a float32 192 x 512 tensor in the preprocessed basis.
The evaluators read only `weights_file` and the `weight_key` entries; any other
field (paths, shapes, seeds, bit widths, reported numbers) is ignored. Every
method found under `outputs/*/artifact.json` is scored. The comparison
baseline `naive_wanda_rtn` (activation-weighted magnitude pruning to 50% per
row, then per-row symmetric 4-bit round-to-nearest) is computed by the
evaluator itself; a submitted method with that name is ignored.

## Gates (operating point)

Per experiment and method, the evaluator checks: tensor present, shape
192 x 512, finite values, at least 50% exact zeros, and every row on a uniform
grid of at most 16 levels including zero (tolerance 1e-3 of a grid step, to
absorb float32 rounding). A tensor that passes is scored after projection onto
its validated grid: each value is replaced by `step_r * k`, where `step_r` is
the row's grid step (its smallest nonzero magnitude divided by the smallest
integer that puts the row on a grid) and `k` the nearest integer code. What is
scored is exactly what one per-row scale plus 4-bit codes can store; deviations
inside the tolerance carry no information. A method that fails any gate on an
experiment, or omits the experiment, is scored there at the failure floor: the
score of an all-zero layer (`relative_output_mse` = 1,
`relative_output_mse_p95` = 1, `hessian_objective` of the zero layer).
Reconstruction metrics of passing methods are also capped at this floor. The
source weights are verified by SHA-256; if they do not match, the evaluation
aborts.

## Metrics (per experiment, on 32,768 held-out activation probes)

- `relative_output_mse` (primary, lower is better): mean squared error of the
  compressed layer's outputs divided by the original layer's output energy.
- `relative_output_mse_p95` (lower is better): 95th percentile over output
  rows of the per-row relative output error.
- `hessian_objective` (lower is better): (1/rows) * sum_r dw_r H dw_r^T with
  `H = 2 E[x x^T] + 0.01 mean(diag) I` estimated on the held-out probes,
  where dw is the compressed-minus-original weight.
- `sparsity_pct`: measured percentage of zeros. Reported, gated at >= 50%, not
  ranked.

## Rank

`rank = sum_exp weight_exp * sum_metric |coefficient| * improvement`, where
improvement is the reduction relative to the reference for lower-is-better
metrics. Weights and coefficients are in `scoring/reference.json`: each of the
seven experiments has weight 1/7, and the coefficients are
`relative_output_mse` 1.0, `relative_output_mse_p95` 0.35,
`hessian_objective` 0.5 and `sparsity_pct` 0.

## Scripts

- `scripts/evaluate.sh` -> `scoring/scores.json` (visible probes, for
  development)
- `scripts/evaluate_train.sh` -> `scoring/scores_train.json` (same visible
  probes)
- `scripts/evaluate_test.sh` (no arguments) -> `scoring/scores_test.json`
  (hidden held-out probes). Any existing score file is deleted before scoring,
  and the script exits non-zero when no submitted method is found.

Train and test use independent probe draws of the same size from the same
distribution, both independent of the calibration set. The train probes are
fixed and stored as their second moment in
`eval/train/train_probe_statistics.safetensors`; the test probes exist only
inside the hidden evaluator. Failure reasons are listed under each
experiment's `failures` entry.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
