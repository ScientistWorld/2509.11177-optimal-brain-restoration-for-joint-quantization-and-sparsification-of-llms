# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopped at `core_claim_plus`: the core OBR computation is implemented and
  validated on seven real Qwen2.5-1.5B layer slices with independent artifact
  scoring. Full-model perplexity/zero-shot evaluation and activation/KV
  quantization remain for higher milestones.
