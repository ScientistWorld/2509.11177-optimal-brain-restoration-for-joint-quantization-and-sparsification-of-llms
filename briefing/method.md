# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
post-compression compensation method for joint sparsification and quantization.
For each linear layer, it estimates a Hessian/Fisher matrix `H = 2XX^T` from
calibration activations, decouples the objective row-wise, and transfers errors
from compressed entries to retained entries with a closed-form group solve
`dw_R = -H_RR^{-1} H_RE e_E`.

For each weight row, OBR first applies a pruning mask (WANDA by default). The
evicted entries are zeroed, and their lost contribution is compensated on the
retained entries by solving the Hessian subproblem. The retained set is then
split by a fixed ratio `alpha` (0.5): the round-to-nearest error of the first
group is compensated onto the second group by another Hessian subproblem.
Finally the compensated sparse matrix is quantized with per-row symmetric 4-bit
RTN (OBR_RTN).

Implementation: `method/obr_core.py` (`obr_rtn_compress`), driven by
`method/run_layer_benchmark.py`, which writes `outputs/layer_benchmark/`.
The paper evaluates full LLMs with Hadamard-rotated weights, 128 x 2048
WikiText2 calibration tokens, W4A4KV4 quantization and 50% sparsity. This
workspace applies the same weight-side steps (rotate, WANDA mask, OBR pruning
compensation, OBR quantization compensation, RTN) to seven 192 x 512
Qwen2.5-1.5B-Instruct layer slices, with 32,768 calibration activations per
layer. That is 64 per input dimension, the paper's tokens-per-dimension ratio.
The calibration set is supplied as its second moment `S = X^T X / n`, which is
all OBR uses: `H = 2S` (plus 1% mean-diagonal damping) and the WANDA score
`|W_ij| * sqrt(S_jj)`.
The paper's activation and KV-cache quantization and its full-model
perplexity and zero-shot evaluation are outside this scaled benchmark.
