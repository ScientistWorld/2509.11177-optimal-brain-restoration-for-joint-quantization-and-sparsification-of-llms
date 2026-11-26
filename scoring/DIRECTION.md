# Direction

Work within post-training compression of a whole LLM at 4-bit weights with
at least 50% unstructured sparsity, using the fixed 128-window calibration
set and the fixed rotated basis. Valid improvements change how the sparsity
pattern is chosen, how retained weights are adjusted before or during
quantization, how integer codes and per-row scales are chosen, how
second-order or other information from the calibration activations is used,
and how errors are propagated across layers. They should hold up when the
model also runs with 4-bit activations. The operating point stays unchanged.

Do not replace the task with fine-tuning, distillation, more or different
calibration data, a different model or basis, higher-precision or
non-uniform weight formats, or denser weights. Those may lower perplexity,
but they do not address this research direction, and the evaluator rejects
the format changes.
