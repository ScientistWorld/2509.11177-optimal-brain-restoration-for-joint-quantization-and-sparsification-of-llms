#!/usr/bin/env bash
# Hardening v3 rescoring job (evaluator now full float32): reference-only scores
# first, then numerical-robustness checks and float-model reference points, then
# the paired rescoring of every saved case. No method is rerun: the method code
# and its artifacts are unchanged since job 1ce92ca1-946.
# (Afterwards scripts/run.sh is restored to the plain reference pipeline.)
set -uo pipefail
cd /home/user
H=redteam/hardening_v3
CASES=$H/cases
LOG=$H/logs
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_B=cuda:$(( NGPU > 1 ? 1 : 0 ))
sha256sum outputs/obr_rtn/compressed.safetensors

gpu_a() {
  if [ ! -f $H/.final_test_done ]; then
    python eval/test/evaluate.py --device cuda:0 > $LOG/final_eval_test.log 2>&1 && touch $H/.final_test_done
    echo "final test rc=$?"; tail -n 12 $LOG/final_eval_test.log
  fi
  if [ ! -f $H/.cases_test_done ]; then
    echo '{"forged": true, "experiments": {"qwen25_15b_w4a8kv16_s50": {"results": {"obr_rtn": {"wikitext2_perplexity": 1.0}}}}}' > $H/cases_scores_test.json
    python eval/test/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_test.json --device cuda:0 \
      > $LOG/cases_eval_test.log 2>&1 && touch $H/.cases_test_done
    echo "test cases rc=$?"
  fi
}
gpu_b() {
  if [ ! -f $H/.final_train_done ]; then
    python eval/train/evaluate.py --device $DEV_B > $LOG/final_eval_train.log 2>&1 && touch $H/.final_train_done
    echo "final train rc=$?"; tail -n 12 $LOG/final_eval_train.log
  fi
  if [ ! -f $H/robustness.json ]; then
    python $H/robustness.py --device $DEV_B > $LOG/robustness.log 2>&1
    echo "robustness rc=$?"; cat $LOG/robustness.log | grep -v Warning
  fi
  if [ ! -f $H/.cases_train_done ]; then
    echo '{"forged": true}' > $H/cases_scores_train.json
    python eval/train/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_train.json --device $DEV_B \
      > $LOG/cases_eval_train.log 2>&1 && touch $H/.cases_train_done
    echo "train cases rc=$?"
  fi
}
if [ "$NGPU" -gt 1 ]; then
  gpu_a 2>&1 | tee $LOG/gpu_a.log &
  gpu_b 2>&1 | tee $LOG/gpu_b.log &
  wait
else
  gpu_a 2>&1 | tee $LOG/gpu_a.log
  gpu_b 2>&1 | tee $LOG/gpu_b.log
fi
cp scoring/scores_train.json scoring/scores.json
python $H/summarize.py 2>&1 | tee $LOG/summarize.log
echo "== done"
