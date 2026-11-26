> Superseded by `HARDENING.md` (hardening v3): the gym is now the whole-model Qwen2.5-1.5B
> benchmark; the layer-slice benchmark described below no longer exists.

> Superseded in part by `HARDENING.md` (iteration 11): the evaluator
> interface, metrics, calibration size and scores described below predate it.

# Verification Report

## Initial Assessment

The workspace started this final pass at `core_claim_plus`. The implemented
method is identifiable as the paper's OBR-style post-training joint
quantization and sparsification algorithm, and the benchmark uses real
Qwen2.5-1.5B weight slices with artifact-based evaluation.

The claimed milestone remains justified: the method improves reconstruction
error over the simple direct sparsify-plus-quantize baseline on seven attention
and MLP projection slices while preserving the 4-bit and approximately 50%
sparsity constraints.

## Issues Found

- Minor: the public `scoring/scores.json` had been generated before the current
  evaluator added p95 reconstruction error and explicit constraint-error
  metrics. The train/test score files already had the newer schema, but the
  primary score file needed a container refresh.
- Residual limitation: the gym is a scaled layer-reconstruction benchmark, not a
  full-model WikiText2 and zero-shot evaluation reproduction.

## Fixes Applied

- Submitted CPU test job `5cb30d9e-6fa`, which reran `scripts/run.sh` in the
  packaged container.
- The job regenerated `scoring/scores.json`, `scoring/scores_train.json`, and
  `scoring/scores_test.json` from compressed tensor artifacts.
- The job passed `python validate.py --post-design --compare`; the validator
  confirmed scoring structure, method/eval separation, train/test evaluator
  wiring, method-key consistency, and train/test discrimination.
- Updated `CHECKLIST.md`, `PROGRESS.md`, and `MILESTONES.md` to record the
  completed refresh.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the implemented OBR method and generated scores as a baseline. From-scratch
agents can use the problem definition, data utilities, evaluator, constraints,
and direction documents without importing from `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled layer-reconstruction benchmark rather than full-model
  perplexity and zero-shot evaluation.
