# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is to compress pretrained transformer linear
weights so they are both low-bit and sparse (4-bit weights with at least 50%
zeros, an operating point that sparse low-bit GEMM kernels can execute) while
preserving the layer behavior that downstream language modeling depends on.
This is a post-training problem: no retraining, only a calibration set.

The benchmark uses seven real weight matrices from Qwen2.5-1.5B-Instruct layer
0 (attention q/k/v/o and MLP gate/up/down projections), each cut to a fixed
192 x 512 block. `data/layer_benchmark.py` provides, per layer:

- the fixed source weight slice (read from the pinned checkpoint fetched by
  `scripts/download.sh`),
- a fixed orthogonal preprocessing (random-sign Walsh-Hadamard transform)
  applied to both weights and activations; the evaluator scores the
  compressed weight in this preprocessed basis,
- the fixed calibration set: 32,768 activation vectors per layer (64 per
  input dimension), provided as its second-moment matrix `E[x x^T]`
  (512 x 512, preprocessed basis; `calibration_second_moment(i)` or
  `benchmark_layer(i).calibration_moment`). The layer-output squared error
  that the benchmark measures depends on the activations only through this
  matrix, so it holds all the calibration information that error can use.
  Raw vectors and the generating distribution are not provided.

A method must write compressed weight tensors (one per layer) that satisfy the
operating point:

- every row is `s_r * k` with a per-row float scale `s_r` and integer codes `k`
  spanning at most 16 consecutive levels that include 0 (signed or zero-point
  INT4 with one scale per output row); store the dequantized values as float32,
- at least 50% of the entries of each 192 x 512 tensor are exactly zero.

Success means lower held-out layer-output reconstruction error than the
provided simple compression baseline at that operating point. Held-out
evaluation activations are independent draws from the same distribution as the
calibration set; only the hidden evaluator produces them. The visible train
evaluator scores on a separate fixed probe set of the same size.
