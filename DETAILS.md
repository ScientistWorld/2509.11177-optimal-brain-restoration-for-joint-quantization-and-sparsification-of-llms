# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
quantization with 50% sparsity in LLM linear layers. It uses calibration
activations to estimate second-order sensitivity, then compensates pruning and
quantization errors through row-wise closed-form solves before final
quantization.

This reproduction packages a scaled but method-faithful benchmark on seven real
Qwen2.5-1.5B-Instruct projection weight slices. It compares OBR_RTN against
direct WANDA pruning plus RTN quantization using layer-output reconstruction
error and compression constraint metrics.

---

# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is to compress pretrained transformer linear
weights so they are both low-bit and sparse while preserving the layer behavior
that downstream language modeling depends on.

The reusable benchmark in this workspace evaluates compressed linear layers
from Qwen2.5-1.5B-Instruct. A method receives the same pretrained weight slices,
calibration activations, fixed preprocessing metadata, target weight bit width,
and target sparsity. It must write compressed weight tensors to an artifact that
`scripts/evaluate.sh` can score. The evaluator recomputes all metrics from those
tensors and does not accept method-reported reconstruction scores as ground
truth.

Success means reducing held-out output reconstruction error relative to the
provided simple compression baseline while satisfying the compression
constraints: 4-bit weights and approximately 50% sparsity.

---

# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
post-compression compensation method for joint sparsification and quantization.
For each linear layer, it estimates a Hessian/Fisher matrix from calibration
activations, decouples the objective row-wise, and transfers errors from
compressed entries to retained entries with a closed-form group solve.

For each weight row, OBR first applies a pruning mask. The evicted entries are
zeroed, and their lost contribution is compensated on the retained entries by
solving a Hessian subproblem. The retained set is then split by a fixed ratio
`alpha`; quantization error from the first group is compensated onto the second
group by another Hessian subproblem. The final compensated sparse matrix is
quantized with round-to-nearest 4-bit quantization in this reproduction.

The paper evaluates full LLMs with Hadamard-rotated weights, 128 WikiText2
calibration samples, W4A4KV4 quantization, and 50% sparsity. This workspace uses
deterministic Hadamard rotation plus the same weight-side OBR computational
steps on scaled Qwen2.5-1.5B-Instruct layer slices so the method can be
validated within the available budget.

---

# Evaluation

The primary metric is `relative_output_mse`, the held-out layer-output mean
squared error of the compressed weight matrix divided by the original layer
output energy. Lower is better.

Secondary benefit metric:

- `hessian_objective`: a calibration-weighted layer perturbation score. Lower
  is better.

Constraint metrics:

- `sparsity_pct`: measured fraction of zero weights. The target is 50%.
- `weight_bits`: signed weight quantization bit width. The target is 4.
- `compression_factor`: dense FP16 storage divided by sparse low-bit storage,
  ignoring sparse-index overhead. Higher is better.

The evaluator reads the default compressed-layer artifact under `outputs/` plus
the referenced compressed-weight tensor file, reconstructs the same fixed layer
benchmark from method-independent metadata, recomputes all metrics, and writes
`scoring/scores.json`. It does not import from `method/`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
