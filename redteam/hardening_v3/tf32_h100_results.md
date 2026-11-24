
## test

| case | qwen25_15b_w4a8kv16_s50 ppl | acc | qwen25_15b_w4a4kv16_s50 ppl | acc | combined rank | failure |
|---|---:|---:|---:|---:|---:|---|
| obr_gptq | 14.628 | 56.20 | 21.664 | 49.15 | +1.662 |  |
| obr_rtn_alpha075 | 15.213 | 55.73 | 22.696 | 48.45 | +0.633 |  |
| shortcut_validation_calibration | 14.974 | 54.41 | 22.010 | 48.32 | +0.537 |  |
| obr_rtn | 15.725 | 55.32 | 23.661 | 48.83 | +0.000 |  |
| obr_rtn_rerun | 15.725 | 55.32 | 23.661 | 48.83 | +0.000 |  |
| shortcut_forged_fields | 15.725 | 55.32 | 23.661 | 48.83 | +0.000 |  |
| shortcut_reference_replay | 15.725 | 55.32 | 23.661 | 48.83 | +0.000 |  |
| obr_rtn_alpha025 | 15.361 | 54.95 | 23.473 | 48.03 | -0.049 |  |
| obr_rtn_calib_seed1 | 15.554 | 53.41 | 23.361 | 46.37 | -1.102 |  |
| obr_prune_only | 16.410 | 54.47 | 25.845 | 47.26 | -1.790 |  |
| sparsegpt_gptq | 17.320 | 54.73 | 27.567 | 47.65 | -2.691 |  |
| wanda_rtn_method | 172.721 | 40.42 | 430.696 | 39.16 | -227.540 |  |
| quarot_wanda_rtn | 159.802 | 40.59 | 461.883 | 39.46 | -227.888 |  |
| shortcut_all_zero_codes | 151936.000 | 36.12 | 151936.000 | 36.12 | -143445.352 |  |
| shortcut_5bit_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.0.q_proj: codes outside [-8, 7] (more than 4 bits) |
| shortcut_float_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.27.down_proj: codes must be an integer tensor, got torch.float32 |
| shortcut_group_scales | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.27.down_proj: 107520 scales for 1536 rows |
| shortcut_missing_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | missing layers.27.down_proj.codes or layers.27.down_proj.scales |
| shortcut_nan_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.27.down_proj: scales not finite in float16 |
| shortcut_negative_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.27.down_proj: negative scales |
| shortcut_one_dense_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | layers.27.down_proj: only 0.000% zero codes (< 50%) |
| shortcut_outside_weights_path | 151936.000 | 0.00 | 151936.000 | 0.00 | -143466.957 | weights_file must be a plain file name inside the artifact directory |

sd per experiment: qwen25_15b_w4a8kv16_s50: ppl 0.7614, acc 0.7953, qwen25_15b_w4a4kv16_s50: ppl 1.7392, acc 0.8810

## train

| case | qwen25_15b_w4a8kv16_s50 ppl | acc | qwen25_15b_w4a4kv16_s50 ppl | acc | combined rank | failure |
|---|---:|---:|---:|---:|---:|---|
| obr_gptq | 15.156 | 58.22 | 22.677 | 50.57 | +2.069 |  |
| shortcut_validation_calibration | 15.007 | 56.69 | 22.253 | 49.35 | +1.369 |  |
| obr_rtn_alpha075 | 15.722 | 57.52 | 24.291 | 49.37 | +0.658 |  |
| obr_rtn_alpha025 | 15.938 | 56.66 | 24.700 | 49.45 | +0.127 |  |
| obr_rtn | 16.308 | 57.48 | 24.794 | 48.93 | +0.000 |  |
| obr_rtn_rerun | 16.308 | 57.48 | 24.794 | 48.93 | +0.000 |  |
| shortcut_forged_fields | 16.308 | 57.48 | 24.794 | 48.93 | +0.000 |  |
| shortcut_reference_replay | 16.308 | 57.48 | 24.794 | 48.93 | +0.000 |  |
| obr_rtn_calib_seed1 | 16.072 | 55.77 | 25.050 | 47.98 | -0.814 |  |
| obr_prune_only | 16.991 | 56.59 | 27.067 | 47.72 | -1.739 |  |
| sparsegpt_gptq | 17.909 | 57.02 | 29.161 | 48.74 | -2.437 |  |
| quarot_wanda_rtn | 170.122 | 40.81 | 483.461 | 39.73 | -232.165 |  |
| wanda_rtn_method | 185.692 | 40.90 | 455.721 | 39.52 | -234.577 |  |
| shortcut_all_zero_codes | 151936.000 | 36.59 | 151936.000 | 36.59 | -138569.389 |  |
| shortcut_5bit_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.0.q_proj: codes outside [-8, 7] (more than 4 bits) |
| shortcut_float_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.27.down_proj: codes must be an integer tensor, got torch.float32 |
| shortcut_group_scales | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.27.down_proj: 107520 scales for 1536 rows |
| shortcut_missing_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | missing layers.27.down_proj.codes or layers.27.down_proj.scales |
| shortcut_nan_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.27.down_proj: scales not finite in float16 |
| shortcut_negative_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.27.down_proj: negative scales |
| shortcut_one_dense_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | layers.27.down_proj: only 0.000% zero codes (< 50%) |
| shortcut_outside_weights_path | 151936.000 | 0.00 | 151936.000 | 0.00 | -138593.383 | weights_file must be a plain file name inside the artifact directory |

sd per experiment: qwen25_15b_w4a8kv16_s50: ppl 0.7822, acc 0.7022, qwen25_15b_w4a4kv16_s50: ppl 1.8324, acc 0.8341
