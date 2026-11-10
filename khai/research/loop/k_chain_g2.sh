#!/usr/bin/env bash
# Retry of k103 (PhoWhisper-large FT) after the whisper_full prepare_inputs fix, then the local fusion that
# k_chain_g.sh skipped. k_chain_g.sh is meanwhile waiting for L1_DONE (C1 starts ~Sun 02:30, after this ends).
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=acc5
LAB=k103b-asr-large
DATA="C:/Project/zalo_ai/data/LifeMate/train+public_test"
note "G2 chain start ($ACC): $LAB"
if ! { [ -f "$W/$LAB/status.txt" ] && grep -q COMPLETE "$W/$LAB/status.txt"; }; then
  if [ -f "$W/$LAB/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py asr_large --account $ACC --label $LAB --collect >> "loop/k_$LAB.log" 2>&1
  else
    $PY -u loop/kiet_run.py asr_large --account $ACC --label $LAB >> "loop/k_$LAB.log" 2>&1
  fi
  note "$LAB: $(grep -h 'KIET RUN' "loop/k_$LAB.log" | tail -1 | cut -c1-300)"
fi
grep -q COMPLETE "$W/$LAB/status.txt" 2>/dev/null || { note "$LAB failed"; exit 1; }
if [ ! -f kiet/fused/asr_public_test_whisper_full.shard0.jsonl ]; then
  PRIM=$(find $W/$LAB/output -path '*/asr/asr_public_test_whisper_full.shard0.jsonl' 2>/dev/null | head -1)
  SEC=$(find $W/k101-gip-full/output -name 'asr_public_test_gipft_lr15_beam.shard0.jsonl' 2>/dev/null | head -1)
  if [ -n "$PRIM" ] && [ -n "$SEC" ] && $PY kiet/fuse/make_fuse_cache.py --data-root "$DATA" --primary "$PRIM" \
       --secondary "$SEC" --out kiet/fused_tmp --model kiet/fuse/fuse_model.json >> loop/k_fuse.log 2>&1; then
    mv kiet/fused_tmp kiet/fused
    note "fused: $(tail -1 loop/k_fuse.log | cut -c1-300)"
  elif [ -n "$PRIM" ]; then
    rm -rf kiet/fused_tmp; mkdir -p kiet/fused_tmp && cp "$PRIM" kiet/fused_tmp/ && mv kiet/fused_tmp kiet/fused
    note "FUSION FAILED (secondary=$SEC), public runs use Whisper-large alone; see loop/k_fuse.log"
  else
    note "no Whisper-large public cache in $LAB output: public runs cannot start"
  fi
fi
note "G2 chain end"
