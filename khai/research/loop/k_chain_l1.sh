#!/usr/bin/env bash
# L1 = rebuild of Kiet's lm-sft-046 (Qwen3.5-4B, 2 epochs, all train, seed 0) on acc4, two Kaggle sessions.
# Waits for the weekly quota reset (Saturday 07:05 local). Resume-safe: a label with pushed_at.txt but no status.txt
# is collected again instead of pushed twice. Report: loop/k_report.txt
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
until [ "$(date +%u)" = "7" ] || { [ "$(date +%u)" = "6" ] && [ "$(date +%H%M)" -ge 0705 ]; }; do sleep 300; done

run() {  # label [kiet_run args...]
  local lab=$1; shift
  [ -f "$W/$lab/status.txt" ] && grep -q COMPLETE "$W/$lab/status.txt" && return 0
  if [ -f "$W/$lab/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py q35 --account acc4 --label "$lab" --collect >> "loop/k_$lab.log" 2>&1
  else
    $PY -u loop/kiet_run.py q35 --account acc4 --label "$lab" "$@" >> "loop/k_$lab.log" 2>&1
  fi
  note "$lab: $(grep -h 'KIET RUN' "loop/k_$lab.log" | tail -1 | cut -c1-300)"
  grep -q COMPLETE "$W/$lab/status.txt" 2>/dev/null
}

note "L1 chain start"
run k001-q35-s0 --seed 0 || { note "k001 failed, stop"; exit 1; }
if grep -q '"stop_reason": "finished"' $W/k001-q35-s0/output/**/train_summary.json 2>/dev/null || \
   grep -rq '"stop_reason": "finished"' $W/k001-q35-s0/output --include=train_summary.json; then
  note "k001 finished in one session"
else
  run k001b-q35-s0 --seed 0 --resume-from k001-q35-s0 || { note "k001b failed, stop"; exit 1; }
fi
note "L1 chain end"
