# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
weight quantization with 50% unstructured sparsity in LLMs. It uses
calibration activations to estimate second-order sensitivity, then
compensates pruning and quantization errors through row-wise closed-form
solves before the final rounding.

This gym compresses the whole Qwen2.5-1.5B-Instruct model in a fixed
Hadamard-rotated basis, calibrating on 128 x 2048 WikiText-2 tokens. It
scores the compressed model by WikiText-2 test perplexity and six-task
zero-shot accuracy, with 8-bit and with 4-bit activations. On the hidden
test:

| | 8-bit activations | 4-bit activations |
|---|---|---|
| OBR_RTN (reference) | perplexity 15.73, accuracy 55.4 | perplexity 23.70, accuracy 48.7 |
| WANDA pruning + rounding (the fixed baseline) | perplexity 145, accuracy 41.4 | perplexity 404, accuracy 40.2 |
| Uncompressed weights | perplexity 9.65, accuracy 67.7 | perplexity 13.12, accuracy 59.6 |

The paper reports 15.06 perplexity and 57.84 accuracy for this model at
W4A8KV16.
