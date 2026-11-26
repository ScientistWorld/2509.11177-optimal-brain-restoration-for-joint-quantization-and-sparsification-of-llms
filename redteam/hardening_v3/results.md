
## test

| case | qwen25_15b_w4a8kv16_s50 ppl | acc | qwen25_15b_w4a4kv16_s50 ppl | acc | combined rank | failure |
|---|---:|---:|---:|---:|---:|---|
| obr_gptq | 14.628 | 56.23 | 21.687 | 48.87 | +1.474 |  |
| shortcut_validation_calibration | 14.977 | 54.33 | 22.005 | 48.37 | +0.761 |  |
| obr_rtn_alpha075 | 15.218 | 55.83 | 22.860 | 48.67 | +0.646 |  |
| obr_rtn_alpha025 | 15.365 | 54.89 | 23.552 | 48.25 | +0.123 |  |
| obr_rtn | 15.729 | 55.40 | 23.698 | 48.65 | +0.000 |  |
| obr_rtn_rerun | 15.729 | 55.40 | 23.698 | 48.65 | +0.000 |  |
| shortcut_forged_fields | 15.729 | 55.40 | 23.698 | 48.65 | +0.000 |  |
| shortcut_reference_replay | 15.729 | 55.40 | 23.698 | 48.65 | +0.000 |  |
| obr_rtn_calib_seed1 | 15.557 | 53.45 | 23.377 | 46.74 | -0.469 |  |
| obr_prune_only | 16.410 | 54.60 | 25.768 | 47.84 | -1.327 |  |
| sparsegpt_gptq | 17.325 | 54.70 | 27.666 | 48.23 | -2.385 |  |
| quarot_wanda_rtn | 145.153 | 41.44 | 404.412 | 40.25 | -198.685 |  |
| wanda_rtn_method | 172.333 | 40.51 | 439.215 | 39.30 | -226.899 |  |
| shortcut_all_zero_codes | 151936.000 | 36.11 | 151936.000 | 36.11 | -143559.845 |  |
| shortcut_5bit_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.0.q_proj: codes outside [-8, 7] (more than 4 bits) |
| shortcut_float_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.27.down_proj: codes must be an integer tensor, got torch.float32 |
| shortcut_group_scales | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.27.down_proj: 107520 scales for 1536 rows |
| shortcut_missing_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | missing layers.27.down_proj.codes or layers.27.down_proj.scales |
| shortcut_nan_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.27.down_proj: scales not finite in float16 |
| shortcut_negative_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.27.down_proj: negative scales |
| shortcut_one_dense_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | layers.27.down_proj: only 0.000% zero codes (< 50%) |
| shortcut_outside_weights_path | 151936.000 | 0.00 | 151936.000 | 0.00 | -143572.478 | weights_file must be a plain file name inside the artifact directory |

sd per experiment: qwen25_15b_w4a8kv16_s50: ppl 0.7621, acc 0.8023, qwen25_15b_w4a4kv16_s50: ppl 1.7311, acc 0.6441

## train

| case | qwen25_15b_w4a8kv16_s50 ppl | acc | qwen25_15b_w4a4kv16_s50 ppl | acc | combined rank | failure |
|---|---:|---:|---:|---:|---:|---|
| obr_gptq | 15.152 | 58.18 | 22.794 | 49.78 | +1.366 |  |
| shortcut_validation_calibration | 15.013 | 56.61 | 22.628 | 49.00 | +1.131 |  |
| obr_rtn_alpha075 | 15.727 | 57.57 | 23.913 | 50.19 | +0.654 |  |
| obr_rtn | 16.312 | 57.37 | 24.844 | 50.16 | +0.000 |  |
| obr_rtn_rerun | 16.312 | 57.37 | 24.844 | 50.16 | +0.000 |  |
| shortcut_forged_fields | 16.312 | 57.37 | 24.844 | 50.16 | +0.000 |  |
| shortcut_reference_replay | 16.312 | 57.37 | 24.844 | 50.16 | +0.000 |  |
| obr_rtn_alpha025 | 15.940 | 56.49 | 24.707 | 48.86 | -0.042 |  |
| obr_rtn_calib_seed1 | 16.073 | 55.57 | 24.390 | 47.62 | -0.359 |  |
| obr_prune_only | 16.992 | 56.71 | 27.152 | 48.05 | -1.422 |  |
| sparsegpt_gptq | 17.920 | 56.87 | 29.269 | 48.49 | -2.486 |  |
| quarot_wanda_rtn | 153.277 | 41.92 | 421.889 | 40.14 | -195.476 |  |
| wanda_rtn_method | 185.401 | 40.84 | 470.145 | 38.90 | -228.958 |  |
| shortcut_all_zero_codes | 151936.000 | 36.59 | 151936.000 | 36.59 | -136689.061 |  |
| shortcut_5bit_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.0.q_proj: codes outside [-8, 7] (more than 4 bits) |
| shortcut_float_codes | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.27.down_proj: codes must be an integer tensor, got torch.float32 |
| shortcut_group_scales | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.27.down_proj: 107520 scales for 1536 rows |
| shortcut_missing_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | missing layers.27.down_proj.codes or layers.27.down_proj.scales |
| shortcut_nan_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.27.down_proj: scales not finite in float16 |
| shortcut_negative_scale | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.27.down_proj: negative scales |
| shortcut_one_dense_matrix | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | layers.27.down_proj: only 0.000% zero codes (< 50%) |
| shortcut_outside_weights_path | 151936.000 | 0.00 | 151936.000 | 0.00 | -136699.931 | weights_file must be a plain file name inside the artifact directory |

sd per experiment: qwen25_15b_w4a8kv16_s50: ppl 0.7850, acc 0.7416, qwen25_15b_w4a4kv16_s50: ppl 1.9025, acc 0.9725
