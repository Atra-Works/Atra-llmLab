#!/bin/bash
# ON the box (INT4 teacher): option A (shared program prefix) + C (program cap 140).
#   T1: throughput, prefix caching ON  (100 pilot items, K=4, --prog-prefix shared)
#   T2: throughput, prefix caching OFF (next 100 pilot items, same settings)
#   P : 50 program items end-to-end with the faster setting; then A3 + A4 with Gemma Q4_0 + d3 LoRA on llama-server (if ~/gemma-q4.gguf)
# usage: bash run_ab2_box.sh <usd_per_hour> <boot_cap_usd> <max_hours>
set -u; cd ~
PRICE=${1:?}; CAP=${2:?}; MAXH=${3:-3}; PY=$HOME/vv/bin/python; Q=$HOME/gs/train/qwen_teacher; W=$HOME/m1b2; mkdir -p $W
FINAL='AB2_DONE|AB2_FAIL'
rm -f ~/ab2_status ~/fetched; status(){ echo "$1 $(date -u +%FT%TZ)" | tee -a ~/ab2_status; }
export D1_PROMPT=$HOME/gs/train/prompt.py
(setsid nohup bash -c "
  waited=0
  while true; do
    up=\$(awk '{print \$1}' /proc/uptime)
    if awk -v u=\$up -v p=$PRICE -v c=$CAP -v m=$MAXH 'BEGIN{exit !(u/3600*p>=c || u>=m*3600)}'; then break; fi
    if grep -q -E '$FINAL' ~/ab2_status 2>/dev/null; then [ -f ~/fetched ] && break; waited=\$((waited+1)); [ \$waited -ge 30 ] && break; fi
    sleep 60
  done; sudo shutdown -h now" > /dev/null 2>&1 < /dev/null &)
trap 'grep -q -E "$FINAL" ~/ab2_status 2>/dev/null || status AB2_FAIL_exit' EXIT
stopv(){ pkill -f "[v]llm serve"; sleep 10; }
run(){ $PY $Q/teacher.py run --url http://localhost:8000 --k 4 --workers ${WORKERS:-64} --gate-mass 0 --prog-prefix shared --max-prog 140 "$@"; }
$PY -c "
import json; it=[json.loads(l)['id'] for l in open('$Q/pilot_items.jsonl')]
open('$W/t1.txt','w').write('\n'.join(it[200:300])+'\n'); open('$W/t2.txt','w').write('\n'.join(it[300:400])+'\n')"
# T1: prefix caching ON
MODEL=/home/ubuntu/int4 PREFIX_CACHE=1 MAX_SEQS=${MAX_SEQS_PC:-128} MAX_BATCHED=8192 bash $Q/serve.sh > $W/serve_t1.log 2>&1 || { tail -5 ~/vllm.log > $W/t1_fail.txt; status AB2_T1_SERVE_FAIL; }
if curl -s localhost:8000/v1/models | grep -q qwen; then
  run --data $Q/pilot_items.jsonl --ids $W/t1.txt --out $W/t1.jsonl > $W/t1.log 2>&1; cp ~/vllm.log $W/vllm_t1.log
fi
stopv
# T2: prefix caching OFF
MODEL=/home/ubuntu/int4 PREFIX_CACHE=0 MAX_SEQS=160 MAX_BATCHED=8192 bash $Q/serve.sh > $W/serve_t2.log 2>&1 || { status AB2_FAIL_serve; exit 1; }
run --data $Q/pilot_items.jsonl --ids $W/t2.txt --out $W/t2.jsonl > $W/t2.log 2>&1; cp ~/vllm.log $W/vllm_t2.log
# pick faster (items/h from progress files)
BEST=$($PY -c "
import json,os
def r(p):
    try: return json.load(open(p))['items_per_hour']
    except Exception: return 0
a,b=r('$W/t1.jsonl.progress.json'),r('$W/t2.jsonl.progress.json'); print('1' if a>b else '0')")
echo "best prefix cache = $BEST" | tee $W/best.txt
if [ "$BEST" = 1 ]; then stopv; MODEL=/home/ubuntu/int4 PREFIX_CACHE=1 MAX_SEQS=${MAX_SEQS_PC:-128} MAX_BATCHED=8192 bash $Q/serve.sh > $W/serve_p.log 2>&1; fi
# P: 50 program items (A1/A2 now; A3 below)
WORKERS=50 run --data $Q/pset50.jsonl --out $W/p50.jsonl > $W/p50.log 2>&1
stopv
# A3 + A4 on Gemma Q4_0 + d3 LoRA
if [ -s ~/gemma-q4.gguf ] && [ -s ~/lora-d3-f16.gguf ]; then
  ~/llama.cpp/build/bin/llama-server -m ~/gemma-q4.gguf --lora ~/lora-d3-f16.gguf --lora-init-without-apply -ngl 99 -c 160000 -np 16 \
    -fa on --seed 0 --port 8080 > $W/gemma.log 2>&1 & GP=$!
  for i in $(seq 1 60); do curl -s -m 3 localhost:8080/health | grep -q ok && break; sleep 5; done
  $PY $Q/teacher.py a3 --in $W/p50.jsonl --out $W/p50_a3.jsonl --data $Q/pset50.jsonl --a3-url http://localhost:8080 --placebo 500 \
    > $W/a3.log 2>&1 || status AB2_A3_FAIL
  kill $GP
else
  echo "no gemma-q4.gguf / lora: A3 deferred" | tee $W/a3.log
fi
status AB2_DONE
