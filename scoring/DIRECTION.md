# Direction

Work within post-training compression for transformer linear layers that
combines low-bit weights with sparse storage. Valid improvements may change how
weights are selected, adjusted, represented, or encoded while preserving the
same compressed-weight problem and evaluation interface.

Do not replace the task with distillation, retraining, dense low-rank
adaptation, or a larger model. Those approaches may improve reconstruction but
do not address the paper's research direction.
