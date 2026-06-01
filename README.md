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
calibration activations, target weight bit width, and target sparsity. It must
write compressed weights or equivalent reconstruction metrics to an artifact
that `scripts/evaluate.sh` can score.

Success means reducing held-out output reconstruction error relative to a direct
prune-then-quantize baseline while satisfying the compression constraints:
4-bit weights and approximately 50% sparsity.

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
the same OBR computational steps on scaled Qwen2.5-1.5B-Instruct layer slices so
the method can be validated within the available budget.

---

# Evaluation

The primary metric is `relative_output_mse`, the held-out layer-output mean
squared error of the compressed weight matrix divided by the original layer
output energy. Lower is better.

Secondary benefit metric:

- `hessian_objective`: the row-wise second-order perturbation objective induced
  by the calibration activation Hessian. Lower is better.

Constraint metrics:

- `sparsity_pct`: measured fraction of zero weights. The target is 50%.
- `weight_bits`: signed weight quantization bit width. The target is 4.
- `compression_factor`: dense FP16 storage divided by sparse low-bit storage,
  ignoring sparse-index overhead. Higher is better.

The evaluator reads `outputs/obr_layer_benchmark/results.json` and writes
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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
