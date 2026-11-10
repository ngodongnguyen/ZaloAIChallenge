#!/usr/bin/env bash
# acc5 side of the rebuild of Kiet's 62.69 pipeline (plan 2026-11-07, deadline 2026-11-16):
#   k101 gip_full   Gipformer 1.5 lr15 on all train audio + public greedy / beam 4              (~1 h)
#   k102 gip_oof    5-fold out-of-fold Gipformer transcripts of train audio (kept for later)     (~45 min)
#   k103 asr_large  PhoWhisper-large LoRA on all train audio + public beam5_prompt               (~4.5 h)
#   fuse (local CPU) Kiet's make_fuse_cache.py + fuse_model.json -> kiet/fused (fallback: Whisper alone)
#   C1   k004-c1-ep3   L1 (from k_chain_j.sh) + 1 epoch, warm start, lr 1e-4, seed 2              (~8.5 h)
# Resume-safe. Report: loop/k_report.txt
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=acc5
DATA="C:/Project/zalo_ai/data/LifeMate/train+public_test"
until [ "$(date +%u)" = "7" ] || { [ "$(date +%u)" = "6" ] && [ "$(date +%H%M)" -ge 0705 ]; }; do sleep 300; done
sleep 240  # the acc4 chain uploads its code dataset first

done_ok() { [ -f "$W/$1/status.txt" ] && grep -q COMPLETE "$W/$1/status.txt"; }
run() {  # stage label [kiet_run args...]
  local st=$1 lab=$2; shift 2
  done_ok "$lab" && return 0
  if [ -f "$W/$lab/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" --collect >> "loop/k_$lab.log" 2>&1
  else
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" "$@" >> "loop/k_$lab.log" 2>&1
  fi
  note "$lab: $(grep -h 'KIET RUN' "loop/k_$lab.log" | tail -1 | cut -c1-300)"
  done_ok "$lab"
}

note "G chain start ($ACC)"
run gip_full k101-gip-full || note "k101 failed"
run gip_oof k102-gip-oof || note "k102 failed (only needed later)"
run asr_large k103-asr-large || note "k103 failed"

if [ ! -f kiet/fused/asr_public_test_whisper_full.shard0.jsonl ]; then
  PRIM=$(find $W/k103-asr-large/output -path '*lm_q35_large/asr/asr_public_test_whisper_full.shard0.jsonl' 2>/dev/null | head -1)
  SEC=$(find $W/k101-gip-full/output -name 'asr_public_test_gipft_lr15_beam.shard0.jsonl' 2>/dev/null | head -1)
  if [ -n "$PRIM" ] && [ -n "$SEC" ] && $PY kiet/fuse/make_fuse_cache.py --data-root "$DATA" --primary "$PRIM" \
       --secondary "$SEC" --out kiet/fused_tmp --model kiet/fuse/fuse_model.json >> loop/k_fuse.log 2>&1; then
    mv kiet/fused_tmp kiet/fused
    note "fused: $(tail -1 loop/k_fuse.log | cut -c1-300)"
  elif [ -n "$PRIM" ]; then  # Kiet's 053 setting (Whisper-large beam5_prompt alone, LB 60.11)
    mkdir -p kiet/fused_tmp && cp "$PRIM" kiet/fused_tmp/ && mv kiet/fused_tmp kiet/fused
    note "FUSION FAILED (secondary=$SEC), public runs use Whisper-large alone; see loop/k_fuse.log"
  else
    note "no Whisper-large public cache: public runs cannot start"
  fi
fi

for i in $(seq 1 288); do [ -f $W/L1_DONE ] && break; sleep 300; done  # up to 24 h
[ -f $W/L1_DONE ] || { note "L1 not done after 24 h, stop"; exit 1; }
run c1 k004-c1-ep3 --seed 2 --epochs 1 --lr 1e-4 --init-from "$(cat $W/L1_DONE)" || note "C1 failed"
note "G chain end"
