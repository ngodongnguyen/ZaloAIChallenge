#!/usr/bin/env bash
# /data/<split>/ -> /result/submission.jsonl
set -eo pipefail
cd /code
python3 /code/predict.py
