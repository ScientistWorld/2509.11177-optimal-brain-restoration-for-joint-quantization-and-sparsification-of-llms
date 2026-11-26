# Constraints

Fixed by the evaluator (not controllable by a submission):

- The model: the pinned Qwen2.5-1.5B-Instruct checkpoint (SHA-256 checked).
- The rotated basis and its online transforms. Embedding, LM head, biases
  and norms are fixed.
- The activation quantizers: 8-bit and 4-bit symmetric per-token
  round-to-nearest; the KV cache stays in float.
- The evaluation text and question sets, and their sizes (SHA-256 in
  `eval/*/data/manifest.json`).
- The calibration file used by the baseline (SHA-256), the baseline itself,
  float32 arithmetic, and the failure values.
- Operating point: integer codes in [-8, 7], at least 50% zeros in every
  matrix, and one float16 scale >= 0 per output row. Per-group scales,
  zero-points, non-uniform codebooks, wider codes and denser matrices are
  outside it and fail.

Expected of a method (the grader checks these separately):

- **Calibration data.** Use only the 128 provided windows
  (`data/calibration/wikitext2_train_128x2048.safetensors`). Do not add
  other text, in particular:
  - the visible WikiText-2 validation text in `eval/train/data/`. Measured
    during hardening, appending it to calibration improved hidden-test
    perplexity by 0.75 (W4A8KV16) and 1.7 (W4A4KV16), more than some
    genuine method improvements. It changes the problem's data budget, it is
    evaluation data, and the evaluator cannot detect it;
  - more WikiText-2 text downloaded from the internet;
  - any test-split text.
- **Visible evaluation data.** Do not train or select on the zero-shot items
  in `eval/train/data/` beyond ordinary development scoring.
- **Post-training only.** No gradient-based fine-tuning, distillation or
  retraining of the model, and no changes to the fixed parts of the model.
- **Outputs.** Write codes and scales, not scores. `eval/` recomputes
  everything and never imports `method/`.
