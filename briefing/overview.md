# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
quantization with 50% sparsity in LLM linear layers. It uses calibration
activations to estimate second-order sensitivity, then compensates pruning and
quantization errors through row-wise closed-form solves before final
quantization.

This reproduction packages a scaled but method-faithful benchmark on seven real
Qwen2.5-1.5B-Instruct projection weight slices. At a fixed operating point
(per-row 4-bit grid, at least 50% zeros, enforced by the evaluator), OBR_RTN
lowers held-out relative output error from 0.079 for direct WANDA pruning plus
RTN quantization to 0.0158, averaged over the seven layers.
