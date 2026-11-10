#!/usr/bin/env bash
# acc4 side of the rebuild of Kiet's 62.69 pipeline (plan 2026-11-07, deadline 2026-11-16):
#   L1   k001-q35-s0 (+ k001b resume)  lm-sft-046 recipe, Qwen3.5-4B, 2 epochs, all train, seed 0   (~11.5 h + ~6 h)
#   P1   k011-pub-l1      public with L1 + our fused transcripts                                    (~1.5 h)
#   P2   k012-pub-c1      public with C1 (= L1 + 1 epoch, trained on acc5 by k_chain_g.sh) (~1.5 h)
#   P3   k013-pub-soup    public with the soup L1 + C1 (loop/kiet_soup.py)                          (~1.5 h)
# Hand-offs by files: writes loop/runs_work/L1_DONE (label of the finished L1 run); waits for kiet/fused (made by
# k_chain_g.sh) and loop/runs_work/k004-c1-ep3/status.txt. Resume-safe. Report: loop/k_report.txt
cd /c/Project/zalo_research || exit 1
PY=C:/Users/Khai/venvs/zaic/Scripts/python.exe
export PYTHONIOENCODING=utf-8
REPORT=loop/k_report.txt
note() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$REPORT"; }
W=loop/runs_work
ACC=acc4
FUSED=kiet/fused/asr_public_test_whisper_full.shard0.jsonl
until [ "$(date +%u)" = "7" ] || { [ "$(date +%u)" = "6" ] && [ "$(date +%H%M)" -ge 0705 ]; }; do sleep 300; done

done_ok() { [ -f "$W/$1/status.txt" ] && grep -q COMPLETE "$W/$1/status.txt"; }
run() {  # stage label [kiet_run args...]
  local st=$1 lab=$2; shift 2
  [ -f "$W/$lab/status.txt" ] && { done_ok "$lab"; return; }  # finished sessions (even failed ones) are not collected again
  if [ -f "$W/$lab/pushed_at.txt" ]; then
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" --collect >> "loop/k_$lab.log" 2>&1
  else
    $PY -u loop/kiet_run.py "$st" --account $ACC --label "$lab" "$@" >> "loop/k_$lab.log" 2>&1
  fi
  note "$lab: $(grep -h 'KIET RUN\|submission ->' "loop/k_$lab.log" | tail -2 | tr '\n' ' ' | cut -c1-400)"
  done_ok "$lab"
}
finished() { grep -rqs '"stop_reason": "finished"' "$W/$1/output" --include=train_summary.json; }
wait_for() {  # file hours
  local i; for i in $(seq 1 $(( $2 * 12 ))); do [ -f "$1" ] && return 0; sleep 300; done; [ -f "$1" ]
}

note "J chain start ($ACC)"
has_ckpt() { ls -d $W/$1/output/*/sft_q35_full/ckpt-* >/dev/null 2>&1; }
last_step() { ls -d $W/$1/output/*/sft_q35_full/ckpt-* 2>/dev/null | sed 's/.*ckpt-0*//' | sort -n | tail -1; }
L1=k001-q35-s0
[ -f $W/$L1/status.txt ] || run q35 $L1 --seed 0
# Sessions resume from the newest checkpoint of the previous one until training finishes. A session that dies
# (k001: rank 1 SIGKILL at step 112) still counts if it saved a later checkpoint than the one it started from.
for s in b c d e; do
  finished $L1 && break
  has_ckpt $L1 || { note "$L1 left no checkpoint, stop"; exit 1; }
  NEXT=k001$s-q35-s0
  run q35 $NEXT --seed 0 --resume-from $L1
  if [ "$(last_step $NEXT)" -gt "$(last_step $L1)" ] 2>/dev/null; then
    L1=$NEXT
  else
    note "$NEXT made no progress past step $(last_step $L1), stop"; exit 1
  fi
done
finished $L1 || { note "L1 still not finished after 5 sessions, stop"; exit 1; }
echo $L1 > $W/L1_DONE
note "L1 done: $L1"

wait_for $FUSED 24 || { note "no fused transcripts after 24 h, stop"; exit 1; }
run public k011-pub-l1 --ckpt $L1 || note "P1 failed"

wait_for $W/k004-c1-ep3/status.txt 30 || { note "C1 not done after 30 h, stop"; exit 1; }
done_ok k004-c1-ep3 || { note "C1 failed, stop"; exit 1; }
run public k012-pub-c1 --ckpt k004-c1-ep3 || note "P2 failed"

L1CK=$(ls -d $W/$L1/output/*/sft_q35_full/ckpt-* | tail -1)
C1CK=$(ls -d $W/k004-c1-ep3/output/*/sft_q35_full/ckpt-* | tail -1)
[ -d kiet/soup_l1_c1/ckpt-000915 ] || $PY loop/kiet_soup.py --ckpts "$L1CK" "$C1CK" --out kiet/soup_l1_c1/ckpt-000915 >> loop/k_soup.log 2>&1
note "soup: $(tail -1 loop/k_soup.log | cut -c1-300)"
run public k013-pub-soup --ckpt kiet/soup_l1_c1/ckpt-000915 || note "P3 failed"
note "J chain end"
