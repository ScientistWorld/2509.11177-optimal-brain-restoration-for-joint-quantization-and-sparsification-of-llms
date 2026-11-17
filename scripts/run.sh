#!/usr/bin/env bash
# TEMPORARY smoke + planning job for the whole-model redesign (hardening v3).
set -uo pipefail
cd /home/user
LOG=redteam/hardening_v3/logs
mkdir -p $LOG
nvidia-smi || true
python -c "import torch, transformers, pyarrow; print('torch', torch.__version__, 'transformers', transformers.__version__, 'pyarrow', pyarrow.__version__, 'cuda', torch.cuda.is_available())"

echo "== build token data"
time python eval/test/build_text_data.py --raw-dir tmp/raw_text --alt-calibration-seed 1 \
  --alt-calibration-out redteam/hardening_v3/calibration_seed1.safetensors || exit 1

echo "== smoke checks"
time python redteam/hardening_v3/smoke.py 2>&1 | tee $LOG/smoke.log

echo "== reference OBR_RTN"
rm -rf outputs/*
time python method/compress_qwen.py --mode obr_rtn --method-name obr_rtn 2>&1 | tee $LOG/obr_rtn.log

echo "== limited train evaluation"
time python eval/train/evaluate.py --scores redteam/hardening_v3/smoke_scores_train_limited.json \
  --limit-windows 16 --limit-items 100 2>&1 | tee $LOG/eval_train_limited.log

echo "== planning variants"
CASES=redteam/hardening_v3/plan_outputs
mkdir -p $CASES
time python method/compress_qwen.py --mode obr_gptq --method-name obr_gptq --output-dir $CASES/obr_gptq 2>&1 | tee $LOG/obr_gptq.log
time python method/compress_qwen.py --mode sparsegpt_gptq --method-name sparsegpt_gptq --output-dir $CASES/sparsegpt_gptq 2>&1 | tee $LOG/sparsegpt_gptq.log
time python method/compress_qwen.py --mode obr_rtn --alpha 0.25 --method-name obr_rtn_alpha025 --output-dir $CASES/obr_rtn_alpha025 2>&1 | tee $LOG/obr_rtn_alpha025.log
cp -r outputs/obr_rtn $CASES/obr_rtn

echo "== full hidden-test evaluation of the planning variants"
time python eval/test/evaluate.py --outputs-dir $CASES --scores redteam/hardening_v3/plan_scores_test.json 2>&1 | tee $LOG/plan_eval_test.log
echo "== done"
