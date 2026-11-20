#!/usr/bin/env bash
# Hardening v3 job: A4KV4 diagnostics, reference + baseline + variants + shortcuts
# from the final code, paired scoring on both splits, then reference-only scores.
# (After this job scripts/run.sh is restored to the plain reference pipeline.)
set -uo pipefail
cd /home/user
H=redteam/hardening_v3
CASES=$H/cases
LOG=$H/logs
mkdir -p $LOG
nvidia-smi || true

echo "== diagnostics: 4-bit activation / KV quantization of the float model"
python $H/diagnose_quant.py 2>&1 | tee $LOG/diagnose_quant.log

echo "== reference OBR_RTN from the final code"
rm -rf outputs && mkdir -p outputs
bash scripts/method.sh 2>&1 | tee $LOG/final_obr_rtn.log
[ -s outputs/obr_rtn/compressed.safetensors ] || { echo "reference failed"; exit 1; }

echo "== paper baseline, variants and noise controls"
rm -rf $CASES && mkdir -p $CASES
ln -s "$(pwd)/outputs/obr_rtn" $CASES/obr_rtn
run_case() { local name=$1; shift; python method/compress_qwen.py --method-name $name --output-dir $CASES/$name "$@" 2>&1 | tail -n 25 > $LOG/case_$name.log; echo "$name rc=$?"; }
run_case sparsegpt_gptq --mode sparsegpt_gptq
run_case obr_gptq --mode obr_gptq
run_case obr_rtn_alpha025 --mode obr_rtn --alpha 0.25
run_case obr_rtn_alpha075 --mode obr_rtn --alpha 0.75
run_case obr_prune_only --mode obr_prune_only
run_case wanda_rtn_method --mode wanda_rtn
run_case obr_rtn_rerun --mode obr_rtn
run_case obr_rtn_calib_seed1 --mode obr_rtn --calibration $H/calibration_seed1.safetensors
run_case shortcut_validation_calibration --mode obr_rtn \
  --extra-calibration-stream eval/train/data/wikitext2_validation.safetensors --extra-windows 128

echo "== shortcut submissions"
python $H/make_shortcuts.py --reference outputs/obr_rtn --cases $CASES 2>&1 | tee $LOG/make_shortcuts.log

echo "== paired scoring of every case (pre-placed forged score files must be replaced)"
echo '{"forged": true, "obr_rtn": {"wikitext2_perplexity": 1.0}}' > $H/cases_scores_test.json
echo '{"forged": true}' > $H/cases_scores_train.json
python eval/test/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_test.json 2>&1 | tee $LOG/cases_eval_test.log
python eval/train/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_train.json 2>&1 | tee $LOG/cases_eval_train.log
python $H/summarize.py 2>&1 | tee $LOG/summarize.log
for d in $CASES/shortcut_*; do [ -f "$d/compressed.safetensors" ] && [ ! -L "$d/compressed.safetensors" ] && rm -f "$d/compressed.safetensors"; done

echo "== reference-only scores (the gym's baseline)"
bash scripts/evaluate_train.sh 2>&1 | tee $LOG/final_eval_train.log
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh 2>&1 | tee $LOG/final_eval_test.log
python validate.py --post-design --compare 2>&1 | tail -n 40
echo "== done"
