# Constraints

Fixed by the evaluator (not controllable by a submission):

- Source weights: the 192 x 512 slices of the pinned Qwen2.5-1.5B-Instruct
  checkpoint, verified by SHA-256; preprocessing: the fixed random-sign
  Hadamard transform; the held-out probe draw and its size; the comparison
  baseline; the failure floor.
- Operating point: every compressed row is `s_r * k` with integer codes
  spanning at most 16 levels including zero (per-row INT4 with one scale per
  output row; non-uniform codebooks, per-group scales and extra float side
  information are outside it), and at least 50% of each tensor is exactly
  zero. Store dequantized float32 values: bf16/fp16 rounding moves values off
  the grid. Passing tensors are scored after projection onto their validated
  grid, so sub-tolerance deviations from it have no effect.

Expected of a method (the grader checks these separately):

- Use only the provided calibration statistic
  (`data/calibration/calibration_second_moments.safetensors`: the second
  moment of 32,768 fixed calibration vectors per layer). The activation
  generator is not public. Do not use the visible train-probe statistic
  (`eval/train/train_probe_statistics.safetensors`) as calibration data: it is
  evaluation data. Pooling it into the calibration set was measured during
  hardening at +0.00007 test rank (+0.00021 on train), below the
  calibration-draw noise, but it changes the problem's data budget.
- Post-training only: no retraining, distillation or changes to the source
  weights.
- Write tensors, not scores. `eval/` recomputes everything and never imports
  `method/`.
