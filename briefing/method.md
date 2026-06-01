# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
post-compression compensation method for joint sparsification and quantization.
For each linear layer, it estimates a Hessian/Fisher matrix from calibration
activations, decouples the objective row-wise, and transfers errors from
compressed entries to retained entries with a closed-form group solve.

For each weight row, OBR first applies a pruning mask. The evicted entries are
zeroed, and their lost contribution is compensated on the retained entries by
solving a Hessian subproblem. The retained set is then split by a fixed ratio
`alpha`; quantization error from the first group is compensated onto the second
group by another Hessian subproblem. The final compensated sparse matrix is
quantized with round-to-nearest 4-bit quantization in this reproduction.

The paper evaluates full LLMs with Hadamard-rotated weights, 128 WikiText2
calibration samples, W4A4KV4 quantization, and 50% sparsity. This workspace uses
deterministic Hadamard rotation plus the same weight-side OBR computational
steps on scaled Qwen2.5-1.5B-Instruct layer slices so the method can be
validated within the available budget.
