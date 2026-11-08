# Direction

Work within post-training compression of transformer linear layers that
combines 4-bit weights with at least 50% unstructured sparsity, using a fixed
calibration set (given as its second-moment matrix). Valid improvements change how the sparsity pattern is chosen,
how the retained weights are adjusted before or during quantization, how
integer codes and per-row scales are selected, or how second-order information
from the calibration activations is used. The operating point stays
unchanged.

Do not replace the task with distillation, retraining, dense low-rank
adaptation, a larger model, more calibration data, higher-precision or
non-uniform weight formats, or denser weights. Those may improve
reconstruction, but they do not address this research direction, and the
evaluator rejects the format changes.
