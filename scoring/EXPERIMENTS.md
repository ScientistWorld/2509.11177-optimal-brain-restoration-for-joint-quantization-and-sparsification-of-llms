# Experiments

Both experiments ask the same question of one submission. At a fixed
compression operating point (every decoder weight matrix of
Qwen2.5-1.5B-Instruct in per-row 4-bit integer codes, at least half of them
zero), and given only a small fixed calibration set, how well does the
compressed model still model language and answer zero-shot questions? The
two experiments differ in how aggressively the activations are quantized at
inference time:

- `qwen25_15b_w4a8kv16_s50` (weight 0.5): 8-bit activations, float KV cache.
  This is the setting the paper reports for this model.
- `qwen25_15b_w4a4kv16_s50` (weight 0.5): 4-bit activations, float KV cache.
  This is the paper's aggressive regime. It tests whether the compressed
  weights stay accurate when the activations are also coarse.

Each experiment reports:

- WikiText-2 perplexity on held-out text (primary, coefficient 1.0);
- mean zero-shot accuracy over six commonsense and reading tasks
  (coefficient 0.25: the metric is noisier than perplexity under small
  changes to the weights);
- the measured sparsity, which is a gate, not a reward.

Compression cannot be traded for quality. A submission that breaks the
operating point on any matrix fails both experiments with the worst values
(perplexity 151936, accuracy 0). Every method works from the same fixed
calibration windows. The hidden test text and question sets are never
available to it.

Reference results on the hidden test:

| method | W4A8KV16 perplexity | W4A8KV16 accuracy | W4A4KV16 perplexity | W4A4KV16 accuracy | sparsity % |
|---|---:|---:|---:|---:|---:|
| `quarot_wanda_rtn` (fixed baseline, computed by the evaluator) | 145.15 | 41.44 | 404.41 | 40.25 | 50.00 |
| `obr_rtn` (reference) | 15.73 | 55.40 | 23.70 | 48.65 | 50.55 |
| uncompressed weights (bound, not a submission) | 9.65 | 67.72 | 13.12 | 59.57 | 0 |

On the visible train split the reference scores 16.31 / 57.37 (W4A8KV16)
and 24.84 / 50.16 (W4A4KV16).

The reference is far from the bound. Better compressions at the same
operating point are known to exist: a variant measured during hardening
reached 14.63 and 21.69 perplexity. A rerun of the reference is
byte-identical. Changing only the evaluation batch shapes moves perplexity
by at most 0.02.
