# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim_plus`: the artifact-based evaluator is validated, the core OBR compensation claim is reproduced across seven scaled layer settings, and higher milestones would require full-model activation/KV quantization plus language-model evaluation.
