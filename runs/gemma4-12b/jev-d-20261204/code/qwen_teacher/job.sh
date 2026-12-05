#!/bin/bash
# One chunk job ON a box. usage: bash job.sh <chunk_name> <kind: run|translate> <K>
# input ~/gs/chunks/<chunk>.jsonl ; output ~/out/<chunk>.jsonl (resumable) ; status ~/out/<chunk>.status:
# DONE | GATE_FAIL_<rc> | FAIL_<rc>. Gates in code: G-T0 running mass >= 0.95 (after 30), G-T1 per PLAN_M1 rev 3 §9 (per-source/format floors, truncation cap; exit 4).
set -u; C=$1; KIND=$2; K=${3:-2}; Q=$HOME/gs/train/qwen_teacher; mkdir -p ~/out
export D1_PROMPT=$HOME/gs/train/prompt.py
rm -f ~/out/$C.status
if [ "$KIND" = translate ]; then
  ~/vv/bin/python $Q/teacher.py translate --url http://localhost:8000 --data ~/gs/chunks/$C.jsonl --out ~/out/$C.jsonl \
    --out-items ~/out/$C.items.jsonl --workers 96 > ~/out/$C.log 2>&1
else
  ~/vv/bin/python $Q/teacher.py run --url http://localhost:8000 --data ~/gs/chunks/$C.jsonl --out ~/out/$C.jsonl --k $K \
    --workers ${WORKERS:-64} --prog-prefix shared --max-prog 140 --gate-mass 0.95 --gate-after 30 --gate-acc 0.95 --gate-acc-after 300 --exclude-ids $Q/exclude_conv.json --retry-think 14000 \
    > ~/out/$C.log 2>&1
fi
RC=$?
N=$(~/vv/bin/python -c "import json,sys;ex=set(json.load(open('$Q/exclude_conv.json')));print(sum(json.loads(l)['id'] not in ex for l in open(sys.argv[1])))" ~/gs/chunks/$C.jsonl); D=$(wc -l < ~/out/$C.jsonl 2>/dev/null || echo 0)
if [ $RC = 0 ] && { [ "$KIND" = translate ] || [ "$D" -ge "$N" ]; }; then echo DONE > ~/out/$C.status
elif [ $RC = 3 ] || [ $RC = 4 ]; then echo GATE_FAIL_$RC > ~/out/$C.status
else echo "FAIL_${RC}_${D}of${N}" > ~/out/$C.status; fi
