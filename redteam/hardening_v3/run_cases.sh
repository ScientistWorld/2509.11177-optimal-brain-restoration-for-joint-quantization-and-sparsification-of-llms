#!/usr/bin/env bash
# Hardening v3 audit harness (GPU; resumable; uses 2 GPUs when present, ~3 h on H100s).
# Reproduces HARDENING.md: reference rerun (determinism), the paper's baseline and
# variants, a calibration redraw, the validation-calibration shortcut, 13 format /
# forgery shortcuts, paired scoring of every case on both splits, numerical
# robustness and float-model reference points. Needs outputs/obr_rtn (scripts/method.sh)
# and redteam/hardening_v3/calibration_seed1.safetensors (build_text_data.py
# --alt-calibration-seed 1 --alt-calibration-out ...).
set -uo pipefail
cd "$(dirname "$0")/../.."
H=redteam/hardening_v3
CASES=$H/cases
LOG=$H/logs
mkdir -p $LOG $CASES
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_B=cuda:$(( NGPU > 1 ? 1 : 0 ))
[ -f outputs/obr_rtn/artifact.json ] || bash scripts/method.sh --device cuda:0
[ -e $CASES/obr_rtn ] || ln -s ../../../outputs/obr_rtn $CASES/obr_rtn
[ -f $H/diagnose_quant.json ] || python $H/diagnose_quant.py > $LOG/diagnose_quant.log 2>&1

run_case() {  # name device args...
  local name=$1 dev=$2; shift 2
  [ -f $CASES/$name/artifact.json ] && return
  python method/compress_qwen.py --method-name $name --output-dir $CASES/$name --device $dev "$@" > $LOG/case_$name.log 2>&1
  echo "$name rc=$?"
}
stream_a() {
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
if [ "$NGPU" -gt 1 ]; then stream_a & stream_b & wait; else stream_a; stream_b; fi
sha256sum outputs/obr_rtn/compressed.safetensors $CASES/obr_rtn_rerun/compressed.safetensors | tee $LOG/determinism.log
python $H/make_shortcuts.py --reference outputs/obr_rtn --cases $CASES > $LOG/make_shortcuts.log 2>&1

score() {  # split device; a pre-placed forged score file must be replaced
  echo '{"forged": true, "experiments": {"qwen25_15b_w4a8kv16_s50": {"results": {"obr_rtn": {"wikitext2_perplexity": 1.0}}}}}' > $H/cases_scores_$1.json
  python eval/$1/evaluate.py --outputs-dir $CASES --scores $H/cases_scores_$1.json --device $2 > $LOG/cases_eval_$1.log 2>&1
  echo "$1 cases rc=$?"
}
score test cuda:0 &
{ [ -f $H/robustness.json ] || python $H/robustness.py --device $DEV_B > $LOG/robustness.log 2>&1; score train $DEV_B; } &
wait
python $H/summarize.py | tee $LOG/summarize.log
