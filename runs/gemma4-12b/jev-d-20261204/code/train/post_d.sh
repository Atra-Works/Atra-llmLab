#!/bin/bash
# PLAN_V5 §4 06:00 block, on instance A after SAVED. GPU0 d2 arms, GPU1 d3 arms (eval_d.sh), GPU2/3 base-thinking records
# (cascade.py forced stage 2, base-only server, budget 768, cuts), then F on GPU0. Writes ~/post_status.
set -u; cd ~; rm -f ~/post_status ~/eval_status; fail(){ echo "FAIL_$1" >> ~/post_status; echo "FAIL_$1"; }
health(){ for i in $(seq 1 200); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
rows_ok(){ python3 -c "import json,sys;n=sum(1 for _ in open('$2'));r=[json.loads(l) for l in open('$1')];e=sum('error' in x for x in r);ids=len({x['id'] for x in r});print('$1',len(r),ids,e);sys.exit(0 if ids==n and len(r)==n and e<=0.005*n else 1)"; }
 export D1_PROMPT=/home/ubuntu/prompt.py; LS=~/llama.cpp/build/bin/llama-server; NP=16
~/vv/bin/python ~/llama.cpp/convert_lora_to_gguf.py /home/ubuntu/lora-d3 --base /home/ubuntu/hf-gemma --outtype f16 --outfile /home/ubuntu/lora-d3-f16.gguf > convert.log 2>&1 \
  || { fail convert; exit 1; }
sha256sum lora-d3-f16.gguf > lora-d3-f16.sha
bash eval_d.sh > eval_d.log 2>&1 & EV=$!
think(){ local ds=$1 gpu=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf -ngl 99 -c $((NP*12000)) -np $NP -fa on --seed 0 --port $port > th_${ds}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP 2>/dev/null; return 1; }
  python3 -c "import sys;r=open('${ds}_eval.jsonl').readlines();[open(f'thin_${ds}.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"
  local pids=""; for k in $(seq 0 $((NP-1))); do rm -f thout_${ds}.$k; ~/vv/bin/python cascade.py http://<ip>:$port thin_${ds}.$k thout_${ds}.$k --T 1 --tau 2 --budget 768 --no-lora --cuts 64,128,192,256,384,512 >> th_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
  for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='thout_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30
  pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python cascade.py http://<ip>:$port thin_${ds}.$k thout_${ds}.$k --T 1 --tau 2 --budget 768 --no-lora --cuts 64,128,192,256,384,512 >> th_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
  cat thout_${ds}.* > think_${ds}.jsonl; rows_ok think_${ds}.jsonl ${ds}_eval.jsonl || fail rows_think_${ds}; kill $SP; wait $SP 2>/dev/null; }
# run 6: base-thinking records produced in parallel on two g6e.2xlarge (think_one.sh), not here
wait $EV
CUDA_VISIBLE_DEVICES=0 $LS -m ~/gemma-q4.gguf --lora ~/lora-d3-f16.gguf --lora-init-without-apply -ngl 99 -c 16384 -np 1 -fa on --seed 0 --port 8430 > f_llama.log 2>&1 & FP=$!
health 8430 || fail server_8430
~/vv/bin/python f_latency.py http://<ip>:8430 F_serving.json od_even_eval.jsonl dev3_even_eval.jsonl > f.log 2>&1 || fail f_latency; test -s F_serving.json || fail f_missing; kill $FP
true
grep -q FAIL ~/post_status 2>/dev/null && echo POST_FAIL >> ~/post_status || echo POST_DONE >> ~/post_status
