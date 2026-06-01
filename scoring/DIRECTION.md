# Direction

Work within post-training joint sparsification and quantization for Hadamard-
rotated transformer linear layers. Valid improvements may change the mask
choice, compensation solve, grouping, damping, rotation parameters, or quantizer
while preserving the same compressed-weight problem.

Do not replace the task with distillation, retraining, dense low-rank
adaptation, or a larger model. Those approaches may improve reconstruction but
do not address the paper's research direction.
