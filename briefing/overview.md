# Overview

Optimal Brain Restoration (OBR) is a post-training method for combining 4-bit
quantization with 50% sparsity in LLM linear layers. It uses calibration
activations to estimate second-order sensitivity, then compensates pruning and
quantization errors through row-wise closed-form solves before final
quantization.

This reproduction packages a scaled but method-faithful benchmark on seven real
Qwen2.5-1.5B-Instruct projection weight slices. It compares OBR_RTN against
direct WANDA pruning plus RTN quantization using layer-output reconstruction
error and compression constraint metrics.
