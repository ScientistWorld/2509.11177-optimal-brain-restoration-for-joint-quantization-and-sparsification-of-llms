# Targets

One submission (per-row INT4 codes with float16 scales for all 196 decoder
matrices of Qwen2.5-1.5B-Instruct, at least 50% zero codes per matrix),
scored in two experiments:

- `qwen25_15b_w4a8kv16_s50` (weight 0.5): 8-bit activations, float KV cache.
- `qwen25_15b_w4a4kv16_s50` (weight 0.5): 4-bit activations, float KV cache.

Ranked metrics per experiment:

- `wikitext2_perplexity` (lower is better, coefficient 1.0, primary):
  WikiText-2 test perplexity, 2048-token windows.
- `avg_zero_shot_accuracy` (higher is better, coefficient 0.25): mean
  accuracy over PIQA, BoolQ, HellaSwag, ARC-Easy, ARC-Challenge and
  WinoGrande.

The rank is the weighted sum of improvements over the reference `obr_rtn`.

Constraint metric: `sparsity_pct` (coefficient 0). Every matrix must have at
least 50% zero codes, codes in [-8, 7], and one finite non-negative float16
scale per row. These are hard gates checked by the evaluator from the
tensors. A violation, a missing matrix or a non-finite result scores both
experiments at perplexity 151936 and accuracy 0.

Reference on the hidden test:

| setting | `obr_rtn` perplexity / accuracy | fixed baseline perplexity / accuracy |
|---|---|---|
| W4A8KV16 | 15.73 / 55.40 | 145.15 / 41.44 |
| W4A4KV16 | 23.70 / 48.65 | 404.41 / 40.25 |
