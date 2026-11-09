#!/usr/bin/env bash
# Out-of-fold Gipformer transcripts of the train audio (the ASR noise the LLM will see on new speakers/apps), E37.
# Fold k: fine-tune Gipformer on every sample outside fold k (14 epochs, as the final model), transcribe fold k with it.
# Runs in env `gip`. Each fold takes ~20 min; a fold whose dump exists is skipped, so a re-run resumes.
#   bash scripts/gipformer_oof.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
K=3
OUT=cache/asr_gip_oof.jsonl

$PY train/make_folds.py --k $K
for k in $(seq 0 $((K - 1))); do
  DUMP=cache/asr_gip_fold$k.jsonl
  M=models/gip_fold$k
  if [ -f "$DUMP" ]; then echo "fold $k done"; continue; fi
  echo "== fold $k: train on the other folds"
  $PY train/gipformer_ft.py --holdout cache/fold_$k.txt --epochs 14 --out "$M" 2>&1 | tee out/gip_fold$k.log
  echo "== fold $k: transcribe it"
  $PY train/gipformer_ft.py --holdout cache/fold_$k.txt --model-dir "$M" --dump "$DUMP"
  rm -rf "$M"  # 263 MB each and not needed after the dump (disk is tight)
done
cat cache/asr_gip_fold*.jsonl > "$OUT"
wc -l "$OUT"
