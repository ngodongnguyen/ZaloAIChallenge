#!/bin/bash
# Trên VM: exp.sh <tên> <data20|data> [cờ docker thêm, vd -v file:/code/...:ro]
# Chạy image offline như máy chấm, có trace; ra /work/out_<tên>/{submission.jsonl,trace.jsonl,run.log}, dòng cuối log EXP_DONE.
n=$1; d=/work/$2; shift 2
img=${IMAGE:-zac2026-soh_12a7:v1}
o=/work/out_$n; rm -rf "$o"; mkdir -p "$o"
docker rm -f "$n" >/dev/null 2>&1
docker run --gpus all --network none --name "$n" -e LIFEMATE_TRACE=/result/trace.jsonl "$@" \
  -v "$d":/data:ro -v "$o":/result "$img" > "$o/run.log" 2>&1
echo "EXP_DONE $n rc=$? lines=$(wc -l < "$o/submission.jsonl" 2>/dev/null)" >> "$o/run.log"
