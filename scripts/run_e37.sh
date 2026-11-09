#!/usr/bin/env bash
# E37: the E19 recipe (rewrites x2, Qwen3.5-4B, 3 epochs, holdout excluded) plus the out-of-fold Gipformer transcripts as extra
# trajectories with the same labels. Needs cache/asr_gip_oof.jsonl from scripts/gipformer_oof.sh (env gip). Runs in env nguyennd.
# Each stage is skipped when its output exists. Prompt switches equal para-q35e3's (all off).
#   bash scripts/run_e37.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export MONEY_HINT=0 RESULT_DIGEST=0 COND_HINT=0 TIME_BUDGET_S=${TIME_BUDGET_S:-400}
TAG=gip-q35e3
SFT=train/sft_$TAG.jsonl
LLM=models/lifemate-llm-$TAG
ASR_CACHE=cache/asr_gip_oof.jsonl
ASR_EVAL=${ASR_EVAL:-models/gipformer_ft15_onnx}     # not trained on the holdout, so holdout numbers stay clean
ASR_SUB=${ASR_SUB:-models/gipformer_final_onnx}      # trained on all train audio, for the submission

for f in "$ASR_CACHE" train/paraphrases.jsonl cache/holdout_all.txt "$ASR_EVAL" "$ASR_SUB"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done

echo "== 1/4 SFT data -> $SFT"
[ -f "$SFT" ] || python train/build_sft.py --root data --asr-cache "$ASR_CACHE" --para train/paraphrases.jsonl --out "$SFT"
wc -l "$SFT"

echo "== 2/4 train 3 epochs -> $LLM (adapter only when SFT_NO_MERGE=1; then run train/merge_adapter.py)"
if [ ! -f "$LLM/config.json" ]; then
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train/sft.py --data "$SFT" --base Qwen/Qwen3.5-4B \
    --out "$LLM" --epochs 3 --max-len 6144 --holdout cache/holdout_all.txt
fi

echo "== 3/4 holdout unseen (ASR_MODEL=$ASR_EVAL), compare with 0.6293 / 132 of para-q35e3 + the same ASR"
P=out/pred_unseen_$TAG.jsonl
[ -f "$P" ] || ASR_MODEL=$ASR_EVAL LLM_MODEL=$LLM python src/infer.py --root data --split train --ids cache/holdout_unseen.txt --out "$P"
python src/eval.py --pred "$P" --root data --split train --detail out/detail_unseen_$TAG.jsonl

echo "== 4/4 public_test submission (ASR_MODEL=$ASR_SUB)"
SUB=out/submission_$TAG.jsonl
[ -f "$SUB" ] || ASR_MODEL=$ASR_SUB LLM_MODEL=$LLM python src/infer.py --root data --split public_test --out "$SUB"
echo "lines: $(wc -l < "$SUB") (expected 634)"
echo "done: $SUB"
