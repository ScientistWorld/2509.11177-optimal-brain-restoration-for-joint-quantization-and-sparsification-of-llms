# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 00:00] - core_claim
- Continuing-agent audit reset the milestone to `core_claim`.
- Found and fixed evaluator integrity issues: method artifacts now contain compressed tensors, and `eval/` recomputes metrics instead of trusting reported scores.
- Submitted a validation job to regenerate tensor artifacts and restore `core_claim_plus` if the seven-layer benchmark still passes.

### [2026-06-01 00:00] - core_claim_plus
- Implemented and ran OBR_RTN closed-form group compensation for pruning and quantization.
- Scored seven Qwen2.5-1.5B projection weight-slice experiments against direct WANDA+RTN at identical W4 and 50% sparsity constraints.
- OBR_RTN improved held-out relative output MSE on every slice while preserving the compression constraints.

## Stop Justification
- Continuing audit in progress; not stopped.
