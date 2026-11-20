#!/usr/bin/env bash
# Hardening v3 job (resumable): reference + baseline + variants + shortcuts from
# the final code on up to 2 GPUs, paired scoring on both splits, then the
# reference-only scores. (Afterwards scripts/run.sh is restored to the plain
# reference pipeline.)
set -uo pipefail
cd /home/user
H=redteam/hardening_v3
CASES=$H/cases
LOG=$H/logs
mkdir -p $LOG
nvidia-smi || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_B=cuda:$(( NGPU > 1 ? 1 : 0 ))
echo "GPUs: $NGPU (stream B on $DEV_B)"

if [ ! -f $H/diagnose_quant.json ]; then
  python $H/diagnose_quant.py 2>&1 | tee $LOG/diagnose_quant.log
fi

# Artifacts from earlier code are discarded once; a resumed run keeps this version's work.
MARK=$H/.v3_final_code_started
if [ ! -f $MARK ]; then
  rm -rf outputs $CASES $H/.cases_*_done
  mkdir -p outputs $CASES
  touch $MARK
fi
mkdir -p outputs $CASES
[ -e $CASES/obr_rtn ] || ln -s "$(pwd)/outputs/obr_rtn" $CASES/obr_rtn

run_case() {  # name device args...
  local name=$1 dev=$2; shift 2
  if [ -f $CASES/$name/artifact.json ]; then echo "$name: already done"; return; fi
  python method/compress_qwen.py --method-name $name --output-dir $CASES/$name --device $dev "$@" \
    > $LOG/case_$name.log 2>&1
  echo "$name rc=$? $(tail -n 3 $LOG/case_$name.log | tr '\n' ' ')"
}
stream_a() {
  if [ ! -f outputs/obr_rtn/artifact.json ]; then
    bash scripts/method.sh --device cuda:0 > $LOG/final_obr_rtn.log 2>&1
    echo "reference rc=$?"
  fi
  run_case obr_gptq cuda:0 --mode obr_gptq
  run_case obr_rtn_alpha025 cuda:0 --mode obr_rtn --alpha 0.25
  run_case obr_prune_only cuda:0 --mode obr_prune_only
  run_case obr_rtn_calib_seed1 cuda:0 --mode obr_rtn --calibration $H/calibration_seed1.safetensors
}
stream_b() {
  run_case obr_rtn_rerun $DEV_B --mode obr_rtn
  run_case sparsegpt_gptq $DEV_B --mode sparsegpt_gptq
  run_case obr_rtn_alpha075 $DEV_B --mode obr_rtn --alpha 0.75
  run_case wanda_rtn_method $DEV_B --mode wanda_rtn
  run_case shortcut_validation_calibration $DEV_B --mode obr_rtn \
    --extra-calibration-stream eval/train/data/wikitext2_validation.safetensors --extra-windows 128
}
echo "== method runs"
if [ "$NGPU" -gt 1 ]; then
  stream_a 2>&1 | tee $LOG/stream_a.log &
  stream_b 2>&1 | tee $LOG/stream_b.log &
  wait
else
  stream_a 2>&1 | tee $LOG/stream_a.log
  stream_b 2>&1 | tee $LOG/stream_b.log
fi
[ -f outputs/obr_rtn/artifact.json ] || { echo "reference failed"; exit 1; }
sha256sum outputs/obr_rtn/compressed.safetensors $CASES/obr_rtn_rerun/compressed.safetensors | tee $LOG/determinism.log

echo "== shortcut submissions"
python $H/make_shortcuts.py --reference outputs/obr_rtn --cases $CASES > $LOG/make_shortcuts.log 2>&1
echo "make_shortcuts rc=$?"

echo "== paired scoring of every case (pre-placed forged score files must be replaced)"
score_cases() {  # split device
  local split=$1 dev=$2
  if [ -f $H/.cases_${split}_done ]; then echo "$split cases: already scored"; return; fi
  echo '{"forged": true, "experiments": {"qwen25_15b_w4a8kv16_s50": {"results": {"obr_rtn": {"wikitext2_perplexity": 1.0}}}}}' \
    > $H/cases_scores_$split.json
  python eval/$split/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_$split.json --device $dev \
    > $LOG/cases_eval_$split.log 2>&1 && touch $H/.cases_${split}_done
  echo "$split cases rc=$?"; tail -n 45 $LOG/cases_eval_$split.log
}
score_cases test cuda:0 &
score_cases train $DEV_B &
wait
python $H/summarize.py 2>&1 | tee $LOG/summarize.log

echo "== reference-only scores (the gym's baseline)"
python eval/test/evaluate.py --device cuda:0 > $LOG/final_eval_test.log 2>&1 &
python eval/train/evaluate.py --device $DEV_B > $LOG/final_eval_train.log 2>&1 &
wait
cp scoring/scores_train.json scoring/scores.json
tail -n 12 $LOG/final_eval_test.log $LOG/final_eval_train.log
echo "== done"
