# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is to compress pretrained transformer linear
weights so they are both low-bit and sparse while preserving the layer behavior
that downstream language modeling depends on.

The reusable benchmark in this workspace evaluates compressed linear layers
from Qwen2.5-1.5B-Instruct. A method receives the same pretrained weight slices,
calibration activations, fixed preprocessing metadata, target weight bit width,
and target sparsity. It must write compressed weight tensors to an artifact that
`scripts/evaluate.sh` can score. The evaluator recomputes all metrics from those
tensors and does not accept method-reported reconstruction scores as ground
truth.

Success means reducing held-out output reconstruction error relative to the
provided simple compression baseline while satisfying the compression
constraints: 4-bit weights and approximately 50% sparsity.
