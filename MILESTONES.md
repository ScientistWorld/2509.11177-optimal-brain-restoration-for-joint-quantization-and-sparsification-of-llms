# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopped; rotated benchmark validation is pending.
