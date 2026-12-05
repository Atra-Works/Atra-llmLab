#!/bin/bash
# 20-item smoke (PLAN_M1 §8 B2) ON the box: mixed items (m1b when present, else teacher_all + P3), K=2, then gates:
# grammar compliance 100 %, thinking present in every sample, mean option mass >= 0.95. Exit 0 = PASS.
# usage: bash smoke.sh [url]      (expects ~/gs/train mirror; serve.sh already up)
set -u -o pipefail
URL=${1:-http://localhost:8000}; PY=${PY:-$HOME/vv/bin/python}; Q=$HOME/gs/train/qwen_teacher; W=$HOME/m1; mkdir -p $W
export D1_PROMPT=$HOME/gs/train/prompt.py
$PY $Q/teacher.py selftest --tok /home/ubuntu/qwen38-fp8 || exit 1
[ -s $W/smoke_items.jsonl ] || $PY $Q/smoke_items.py --out $W/smoke_items.jsonl --n 20 || exit 1
$PY $Q/teacher.py run --url $URL --data $W/smoke_items.jsonl --out $W/smoke.jsonl --k 2 --workers 20 --log-every 5 2>&1 | tee $W/smoke.log
[ "$(wc -l < $W/smoke.jsonl)" -ge 20 ] || { echo "smoke: only $(wc -l < $W/smoke.jsonl)/20 items written"; exit 1; }
$PY $Q/smoke_check.py $W/smoke.jsonl > $W/smoke_check.json; RC=$?; cat $W/smoke_check.json; exit $RC
