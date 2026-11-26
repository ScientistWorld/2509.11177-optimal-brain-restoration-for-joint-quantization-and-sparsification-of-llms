# Evaluation

## Submission interface

Write `outputs/<name>/artifact.json`:

```json
{"method": "<name>", "weights_file": "compressed.safetensors"}
```

In the same directory, write a safetensors file containing, for every block
`i` in 0..27 and projection `p` in `q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj`:

- `layers.{i}.{p}.codes`: integer tensor of the projection's shape
  (`q/o`: 1536 x 1536, `k/v`: 256 x 1536, `gate/up`: 8960 x 1536, `down`:
  1536 x 8960), values in [-8, 7];
- `layers.{i}.{p}.scales`: float tensor with one entry per output row.

The evaluators read only `method` and `weights_file`. They ignore every other
key or field, including model paths, bit widths and claimed scores. Every
method under `outputs/*/artifact.json` is scored. A submission named
`quarot_wanda_rtn` is ignored, because that name is the evaluator's own
baseline. Byte-identical weight files get identical scores.

## Gates (operating point)

For every one of the 196 matrices the evaluator checks that:

- both tensors are present;
- the codes are an integer tensor of the right shape with values in [-8, 7];
- at least 50% of the codes are exactly zero;
- there is exactly one scale per row, and it is finite and >= 0 after
  rounding to float16.

A submission that fails any check on any matrix, is unreadable, or produces
a non-finite perplexity is a failed run. A failed run scores the worst
values in both experiments: perplexity 151936 (the vocabulary size, a
uniform guess) and accuracy 0. Perplexities of passing runs are capped at
the same value. The checkpoint, the evaluation data and the calibration file
are verified by SHA-256; on a mismatch the evaluation aborts.

## Experiments and metrics

Both experiments score the same submission, run in the fixed rotated basis
(`data/qwen_w4.py`) with float32 arithmetic:

- `qwen25_15b_w4a8kv16_s50`: activations entering every decoder linear layer
  are quantized to 8 bits (symmetric, per token, no clipping). The KV cache
  stays in float.
- `qwen25_15b_w4a4kv16_s50`: the same with 4-bit activations.

Metrics per experiment:

- `wikitext2_perplexity` (primary, lower is better): exp of the mean
  next-token negative log-likelihood over non-overlapping 2048-token windows.
  The hidden test uses 146 windows of WikiText-2 test; the train split uses
  128 windows of WikiText-2 validation.
- `avg_zero_shot_accuracy` (higher is better): unweighted mean of six task
  accuracies, using lm-evaluation-harness prompts:
  - acc_norm for PIQA, HellaSwag, ARC-Easy and ARC-Challenge, acc for BoolQ
    and WinoGrande;
  - hidden test: PIQA validation (1838), BoolQ validation (3270), HellaSwag
    validation (fixed 3000-item subset), ARC-Easy test (2376), ARC-Challenge
    test (1172) and WinoGrande validation (1267);
  - train split: similarly sized items from each task's training split.
- `sparsity_pct`: percentage of zero codes over all matrices. Reported only;
  coefficient 0.

## Rank

`rank = sum_exp weight * sum_metric |coefficient| * improvement over the
reference obr_rtn`, with each improvement taken in the metric's better
direction. Weights and coefficients are in `scoring/reference.json`:

- each experiment has weight 0.5;
- coefficients: `wikitext2_perplexity` 1.0, `avg_zero_shot_accuracy` 0.25,
  `sparsity_pct` 0.

## Scripts

All scripts need a GPU (each method takes about 6 minutes per split on an
H100, and the baseline about the same).

- `scripts/evaluate.sh` -> `scoring/scores.json` (train split, for
  development).
- `scripts/evaluate_train.sh` -> `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` (no arguments) -> `scoring/scores_test.json`
  (hidden test). Any existing score file is deleted first, and the script
  exits non-zero when no submission is found.

The baseline `quarot_wanda_rtn` is recomputed from the calibration set on
every run and always appears in the scores. Failure reasons are listed
under each experiment's `failures`, and per-task accuracies under
`zero_shot_accuracy_by_task`.
