# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
