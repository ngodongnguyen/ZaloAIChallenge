#!/usr/bin/env bash
# X2 on acc3 (khai- slugs): PhoWhisper-large LoRA FT like k103b, but trained with prompts (conversation context
# + installed-app names from the catalog, prompt dropout 0.5, loss only on the transcript) and decoded beam5_prompt with
# the same prompts built from the public catalog. Then local fusion with k101 Gipformer, then public with L1 (same LLM
# as k011) so LB(k022) - LB(k011 = 61.26) is the ASR change alone; k023 = hybrid on the unseen-app samples vs k011.
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=acc3
LAB=k104-asr-large-kw
DATA="C:/Project/zalo_ai/data/LifeMate/train+public_test"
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
note "X2 chain start ($ACC)"
run asr_large $LAB --kw-prompt
grep -q COMPLETE "$W/$LAB/status.txt" 2>/dev/null || { note "$LAB failed, stop"; exit 1; }
if [ ! -f kiet/fused_kw/asr_public_test_whisper_full.shard0.jsonl ]; then
  PRIM=$(find $W/$LAB/output -path '*/asr/asr_public_test_whisper_full.shard0.jsonl' 2>/dev/null | head -1)
  SEC=$(find $W/k101-gip-full/output -name 'asr_public_test_gipft_lr15_beam.shard0.jsonl' 2>/dev/null | head -1)
  if [ -n "$PRIM" ] && [ -n "$SEC" ] && $PY kiet/fuse/make_fuse_cache.py --data-root "$DATA" --primary "$PRIM" \
       --secondary "$SEC" --out kiet/fused_kw_tmp --model kiet/fuse/fuse_model.json >> loop/k_fuse_kw.log 2>&1; then
    mv kiet/fused_kw_tmp kiet/fused_kw
    note "fused_kw: $(tail -1 loop/k_fuse_kw.log | cut -c1-300)"
  else
    note "X2 fusion failed (see loop/k_fuse_kw.log), stop"; exit 1
  fi
fi
P=k022-pub-l1-kw
run public $P --ckpt k001d-q35-s0 --fused kiet/fused_kw
SUB=$(ls -t submissions/*_$P.jsonl 2>/dev/null | head -1)
[ -n "$SUB" ] || { note "$P public failed, stop"; exit 1; }
HYB="${SUB%_$P.jsonl}_k023-hybrid-kw-unseen-on-l1.jsonl"
note "hybrid k023: $($PY loop/make_hybrid.py submissions/2026-11-08_k011-pub-l1.jsonl "$SUB" "$HYB")"
note "X2 chain end"
