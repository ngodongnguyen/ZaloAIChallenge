#!/bin/bash
# LifeMate — SOH_12A7: /data/<split>/ -> /result/submission.jsonl
set -e
mkdir -p /result
cd /code
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
/opt/venv/bin/python /code/predict.py
