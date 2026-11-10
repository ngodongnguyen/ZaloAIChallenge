#!/usr/bin/env bash
# X1 = L1 + 1 epoch warm start (same as C1: seed 2, lr 1e-4) with two generalization changes:
#   - transcripts: real out-of-fold ASR errors in the run-time format (kiet/asr_train_noisy, Kiet's make_noisy_cache.py
#     on our k102 OOF Gipformer, WER 7.3%), read by every row (asr_prob 1.0) instead of base Gipformer for half the rows;
#   - Hammer-style function masking of app / tool / parameter names on 33% of rows (kiet/maskaug/mask_tools.py).
# Train on acc5, public on acc4, then the hybrid file that isolates the unseen-app samples vs C1.
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
run() {  # account stage label [kiet_run args...]
  local acc=$1 st=$2 lab=$3; shift 3
  [ -f "$W/$lab/status.txt" ] && return 0
  if [ -f "$W/$lab/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py "$st" --account $acc --label "$lab" --collect >> "loop/k_$lab.log" 2>&1
  else
    $PY -u loop/kiet_run.py "$st" --account $acc --label "$lab" "$@" >> "loop/k_$lab.log" 2>&1
  fi
  note "$lab: $(grep -h 'KIET RUN\|submission ->' "loop/k_$lab.log" | tail -2 | tr '\n' ' ' | cut -c1-400)"
}
X1=k005-x1-mask-noisy
note "X1 chain start"
run acc5 c1 $X1 --seed 2 --epochs 1 --lr 1e-4 --init-from k001d-q35-s0 \
    --transcripts asr_train_noisy --mask-frac 0.33 --asr-prob 1.0
grep -q COMPLETE "$W/$X1/status.txt" 2>/dev/null || { note "X1 train failed, stop"; exit 1; }
note "X1 $(grep -rah 'masked rows' "$W/$X1" 2>/dev/null | head -1 | cut -c1-200)"
P=k015-pub-x1
run acc4 public $P --ckpt $X1
SUB=$(ls -t submissions/*_$P.jsonl 2>/dev/null | head -1)
[ -n "$SUB" ] || { note "X1 public failed, stop"; exit 1; }
HYB="${SUB%_$P.jsonl}_k016-hybrid-x1-unseen-on-c1.jsonl"
note "hybrid: $($PY loop/make_hybrid.py submissions/2026-11-08_k012-pub-c1.jsonl "$SUB" "$HYB")"
note "X1 chain end"
