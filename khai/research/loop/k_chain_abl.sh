#!/usr/bin/env bash
# One continuation of L1 (like C1: seed 2, lr 1e-4, 1 epoch) on ACCOUNT with extra kiet_run args, then its public run
# on the same account and the unseen-app hybrid against C1.
#   bash loop/k_chain_abl.sh ACCOUNT TRAIN_LABEL PUBLIC_LABEL HYBRID_LABEL [kiet_run c1 args...]
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=$1 LAB=$2 PUB=$3 HYBLAB=$4; shift 4
run() {  # stage label [kiet_run args...]
  local st=$1 lab=$2; shift 2
  [ -f "$W/$lab/status.txt" ] && return 0
  if [ -f "$W/$lab/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" --collect >> "loop/k_$lab.log" 2>&1
  else
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" "$@" >> "loop/k_$lab.log" 2>&1
  fi
  note "$lab: $(grep -h 'KIET RUN\|submission ->' "loop/k_$lab.log" | tail -2 | tr '\n' ' ' | cut -c1-400)"
}
note "ablation chain start ($ACC): $LAB $*"
run c1 $LAB --seed 2 --epochs 1 --lr 1e-4 --init-from k001d-q35-s0 "$@"
grep -q COMPLETE "$W/$LAB/status.txt" 2>/dev/null || { note "$LAB train failed, stop"; exit 1; }
run public $PUB --ckpt $LAB
SUB=$(ls -t submissions/*_$PUB.jsonl 2>/dev/null | head -1)
[ -n "$SUB" ] || { note "$PUB public failed, stop"; exit 1; }
HYB="${SUB%_$PUB.jsonl}_$HYBLAB.jsonl"
note "hybrid $HYBLAB: $($PY loop/make_hybrid.py submissions/2026-11-08_k012-pub-c1.jsonl "$SUB" "$HYB")"
note "ablation chain end ($ACC)"
