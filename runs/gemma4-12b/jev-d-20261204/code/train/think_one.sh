#!/bin/bash
# identical to post_d.sh think() (same cascade.py/prompt.py/gguf sha, flags), run on a separate g6e.2xlarge while training runs.
set -u; cd ~; ds=$1; NP=16; LS=~/llama.cpp/build/bin/llama-server; export D1_PROMPT=/home/ubuntu/prompt.py; rm -f think_status
health(){ for i in $(seq 1 200); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
CUDA_VISIBLE_DEVICES=0 $LS -m ~/gemma-q4.gguf -ngl 99 -c $((NP*12000)) -np $NP -fa on --seed 0 --port 8421 > th_${ds}_llama.log 2>&1 & SP=$!
health 8421 || { echo FAIL_server > think_status; exit 1; }
python3 -c "import sys;r=open('${ds}_eval.jsonl').readlines();[open(f'thin_${ds}.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"
for pass in 1 2; do
  [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='thout_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
  [ $pass = 1 ] && rm -f thout_${ds}.*
  pids=""; for k in $(seq 0 $((NP-1))); do python3 cascade.py http://<ip>:8421 thin_${ds}.$k thout_${ds}.$k --T 1 --tau 2 --budget 768 --no-lora --cuts 64,128,192,256,384,512 >> th_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
done
cat thout_${ds}.* > think_${ds}.jsonl; kill $SP
python3 -c "import json,sys;n=sum(1 for _ in open('${ds}_eval.jsonl'));r=[json.loads(l) for l in open('think_${ds}.jsonl')];e=sum('error' in x for x in r);ids=len({x['id'] for x in r});print(len(r),ids,e);sys.exit(0 if ids==n and len(r)==n and e<=0.005*n else 1)" && echo THINK_DONE > think_status || echo FAIL_rows > think_status
