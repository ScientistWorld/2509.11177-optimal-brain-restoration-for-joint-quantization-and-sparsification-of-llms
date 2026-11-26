# Method

The paper proposes Optimal Brain Restoration (OBR), a training-free
compensation framework for joint sparsification and quantization. The
reference implementation is `method/obr_core.py`. `method/compress_qwen.py`
drives it over the whole model and writes `outputs/obr_rtn/`
(`scripts/method.sh`, about 8 minutes on an H100). It follows the official
release (QuaRot branch, `obr_utils.py`):

1. Calibration activations are propagated through the rotated model block by
   block, without activation quantization. Within a block the layers are
   compressed in the order [k, v, q] -> [o] -> [up, gate] -> [down]. Each
   group's input statistics `E[x x^T]` are collected after the earlier groups
   of the block are compressed, and the next block receives the compressed
   block's outputs.
2. Per layer:
   - the Hessian `H = 2 E[x x^T]` (row-wise decoupled), damped by 1% of its
     mean diagonal;
   - a per-row symmetric INT4 quantizer fitted on the dense rotated weight,
     with MSE-optimal clipping (QuaRot `w_clip`);
   - a WANDA mask that prunes 50% of each row by `|W_ij| * ||x_j||`.
3. OBR for pruning: per row, the retained set R1 absorbs the pruned weights,
   `dw_R1 = H_R1R1^{-1} H_R1E1 w_E1`.
4. OBR for quantization: retained columns with index < `alpha * C_in`
   (`alpha` = 0.5) form the eviction set E2, and the rest form R2. E2's
   round-to-nearest error moves onto R2, `dw_R2 = H_R2R2^{-1} H_R2E2 e_E2`.
5. Final round-to-nearest with the step-2 quantizer (OBR_RTN, the reference),
   or GPTQ on the R2 half of the columns (OBR_GPTQ, `--mode obr_gptq`).

All rows of a matrix are solved in fixed-size batches on the GPU, and the
run is deterministic: a rerun is byte-identical. Other modes provide the
paper's SparseGPT+GPTQ baseline (`scripts/baseline.sh`), the uncompensated
WANDA+RTN baseline, and OBR with pruning compensation only.

## Deviations from the paper

- **Model.** Qwen2.5-1.5B-Instruct, which the paper reports in Table 8. The
  main tables use Llama-2/3 7B-70B.
- **Rotation.** A fixed QuaRot-style randomized Hadamard rotation, as in the
  main tables. The paper's Qwen results use FlatQuant's learned transforms
  and clipping.
- **KV cache.** Kept in float. A 4-bit key cache breaks this model even with
  float weights (perplexity about 6000), because of Qwen2's large key
  biases, so 4-bit activations are scored with KV16, as the paper does for
  Llama3-70B.
- **WANDA statistic.** The activation norm is the exact mean of squares. The
  official code applies an unintended running weighting.
