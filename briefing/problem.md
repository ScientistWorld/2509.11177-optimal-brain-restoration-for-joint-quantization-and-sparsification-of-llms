# Problem

Large language model deployment is limited by memory traffic and matrix
multiplication cost. The problem is post-training compression of a whole
pretrained LLM so that its weights are both low-bit and sparse: 4-bit integer
weights with at least 50% zeros, an operating point that sparse low-bit GEMM
kernels can execute, while it keeps modeling language as well as possible
when it also runs with low-bit activations. There is no retraining, only a
small calibration set.

## The model and its basis

The model is Qwen2.5-1.5B-Instruct (28 decoder blocks, hidden size 1536, MLP
size 8960, 12 query / 2 key-value heads), pinned by revision and SHA-256
(`scripts/download.sh`). It is used in a fixed, function-preserving orthogonal
basis, the standard preprocessing for low-bit activation quantization:

- RMSNorm weights are folded into the following linear layers;
- the residual stream is rotated by a fixed random-sign Hadamard matrix;
- values are rotated per head by a 128-point Hadamard;
- fixed online Hadamard transforms run on the activations before `o_proj`
  (across heads), before `down_proj` (8960 points) and on queries and keys
  after RoPE.

Without quantization this basis computes the same function as the
checkpoint. `data/qwen_w4.py` builds it (`build_rotated_model`), runs it
(`layer_forward`, `final_hidden`) and documents the submission format. The
same file is used by both evaluators.

## What a method controls

All 196 decoder linear weights (`q, k, v, o, gate, up, down` in each block), in
the rotated basis. Each matrix is submitted as

- integer codes in [-8, 7] (symmetric INT4), at least half of them exactly 0;
- one non-negative float16 scale per output row.

The weight that is used is `codes * scale[:, None]`. The embedding, LM head,
biases, norms and rotations are fixed and not part of the submission.

## Data

- Calibration: `data/calibration/wikitext2_train_128x2048.safetensors`, 128
  windows of 2048 tokens drawn from the WikiText-2 training split (the
  standard calibration recipe, seed 0). This is the only data a method may
  use.
- The hidden test scores on WikiText-2 *test* text and on the standard
  evaluation splits of six zero-shot tasks. Neither is in the workspace.
- The visible train split (`eval/train/data/`) scores on WikiText-2
  *validation* text and on training-split items of the same six tasks. It is
  for development only, never for calibration.

## Success

Lower perplexity and higher zero-shot accuracy than the reference at the
fixed operating point, when the compressed model runs with 8-bit
activations and also with 4-bit activations. The evaluator's own baseline is
far below the reference: a sparsity mask followed by plain rounding, with no
other change to the weights.
