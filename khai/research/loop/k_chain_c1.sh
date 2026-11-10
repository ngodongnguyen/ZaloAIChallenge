#!/usr/bin/env bash
# C1 on acc5: waits for L1_DONE (written by k_chain_j.sh), then k004-c1-ep3 = L1 + 1 epoch warm start,
# lr 1e-4, seed 2 (replaces the tail of k_chain_g.sh, whose 24 h wait was too short after the k001 crash).
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=acc5
LAB=k004-c1-ep3
note "C1 chain start ($ACC), waiting for L1_DONE"
for i in $(seq 1 576); do [ -f $W/L1_DONE ] && break; sleep 300; done  # up to 48 h
[ -f $W/L1_DONE ] || { note "L1 not done after 48 h, stop"; exit 1; }
if ! { [ -f "$W/$LAB/status.txt" ] && grep -q COMPLETE "$W/$LAB/status.txt"; }; then
  if [ -f "$W/$LAB/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py c1 --account $ACC --label $LAB --collect >> "loop/k_$LAB.log" 2>&1
  else
    $PY -u loop/kiet_run.py c1 --account $ACC --label $LAB --seed 2 --epochs 1 --lr 1e-4 --init-from "$(cat $W/L1_DONE)" >> "loop/k_$LAB.log" 2>&1
  fi
  note "$LAB: $(grep -h 'KIET RUN' "loop/k_$LAB.log" | tail -1 | cut -c1-300)"
fi
grep -q COMPLETE "$W/$LAB/status.txt" 2>/dev/null || note "C1 failed"
note "C1 chain end"
