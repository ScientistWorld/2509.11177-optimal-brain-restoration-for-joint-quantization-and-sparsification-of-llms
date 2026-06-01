# Constraints

Future methods must use the same Qwen2.5-1.5B-Instruct source weights, the same
benchmark tensor names, the same fixed preprocessing metadata, and the same
output artifact format unless they also update the evaluator and scoring schema.

Methods must write compressed tensors and metadata, not final metric values.
`eval/` computes reconstruction error, calibration-weighted perturbation,
sparsity, bit width, and compression factor independently.

The compression target is fixed at 4-bit weights and approximately 50% sparsity.
Improving reconstruction by using denser weights, higher precision weights, or
unreported floating-point side information is not a valid improvement.

Evaluation must remain method-agnostic: code under `eval/` must not import from
`method/`.
