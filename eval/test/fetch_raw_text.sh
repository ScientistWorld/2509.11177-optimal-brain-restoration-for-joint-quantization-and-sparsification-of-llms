#!/usr/bin/env bash
# Maintenance: fetch the public raw text behind the benchmark's committed token
# data (needs internet). Then, in the container:
#   python eval/test/build_text_data.py --raw-dir <dir>
# The raw files include the hidden evaluation splits: keep <dir> outside data/
# and delete it after building.
set -euo pipefail
OUT="${1:?usage: fetch_raw_text.sh <output-dir>}"
mkdir -p "$OUT"
cd "$OUT"
HF=https://huggingface.co/datasets
get() { [ -s "$1" ] || curl -sfL --retry 3 -o "$1" "$2"; }

for s in train validation test; do
  get "wikitext2_$s.parquet" "$HF/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/$s-00000-of-00001.parquet"
done
for s in train validation; do
  get "boolq_$s.parquet" "$HF/google/boolq/resolve/main/data/$s-00000-of-00001.parquet"
  get "hellaswag_$s.parquet" "$HF/Rowan/hellaswag/resolve/main/data/$s-00000-of-00001.parquet"
  get "winogrande_$s.parquet" "$HF/allenai/winogrande/resolve/main/winogrande_xl/$s-00000-of-00001.parquet"
done
for s in train test; do
  get "arc_easy_$s.parquet" "$HF/allenai/ai2_arc/resolve/main/ARC-Easy/$s-00000-of-00001.parquet"
  get "arc_challenge_$s.parquet" "$HF/allenai/ai2_arc/resolve/main/ARC-Challenge/$s-00000-of-00001.parquet"
done
for f in train.jsonl train-labels.lst valid.jsonl valid-labels.lst; do
  get "piqa_$f" "https://yonatanbisk.com/piqa/data/$f"
done
ls -la
