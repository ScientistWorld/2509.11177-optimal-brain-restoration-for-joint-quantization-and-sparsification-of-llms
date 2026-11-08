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
  the grid.

Expected of a method (the grader checks these separately):

- Use only the provided calibration set (`calibration_activations`, 32,768
  vectors per layer). Do not draw extra samples from the activation generator,
  read its internal parameters, or reuse the train-split evaluation probes as
  calibration data. Each of these was measured during hardening to gain no more
  than the calibration-draw noise, but each changes the problem's data budget.
- Post-training only: no retraining, distillation or changes to the source
  weights.
- Write tensors, not scores. `eval/` recomputes everything and never imports
  `method/`.
