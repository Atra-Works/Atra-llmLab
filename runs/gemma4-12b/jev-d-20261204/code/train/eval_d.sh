#!/bin/bash
# PLAN_D rev2 §6 (parallelised): one adapter per server (eval_remote.sh flags), d2 on GPU0 / d3 on GPU1 concurrently.
set -u; cd ~; fail(){ echo "FAIL_$1" >> ~/post_status; echo "FAIL_$1"; }
health(){ for i in $(seq 1 200); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
rows_ok(){ python3 -c "import json,sys;n=sum(1 for _ in open('$2'));r=[json.loads(l) for l in open('$1')];e=sum('error' in x for x in r);ids=len({x['id'] for x in r});print('$1',len(r),ids,e);sys.exit(0 if ids==n and len(r)==n and e<=0.005*n else 1)"; }
 NP=16; LS=~/llama.cpp/build/bin/llama-server; export D1_PROMPT=/home/ubuntu/prompt.py
shard(){ python3 -c "import sys;r=open('$1').readlines();[open(f'$2.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"; }
for ds in od_even dev3_even; do shard ${ds}_eval.jsonl in_$ds; done
arm(){ local arm=$1 gpu=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf --lora ~/lora-$arm-f16.gguf --lora-init-without-apply -ngl 99 -c $((NP*20000)) -np $NP -fa on --seed 0 --port $port > ev_${arm}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP 2>/dev/null; return 1; }
  for ds in od_even dev3_even; do rm -f out_${arm}_${ds}.*
    for pass in 1 2; do
      [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='out_${arm}_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
      local pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python student_probs.py http://<ip>:$port in_$ds.$k out_${arm}_${ds}.$k --scale 1 --lora-id 0 >> sp_${arm}_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
    done
    cat out_${arm}_${ds}.* > ${arm}_${ds}.jsonl; rows_ok ${arm}_${ds}.jsonl ${ds}_eval.jsonl || fail rows_${arm}_${ds}
  done
  kill $SP; wait $SP 2>/dev/null; echo ARM_DONE $arm; }
arm d2 0 8412 & A=$!; arm d3 1 8413 & B=$!; wait $A $B
grep -q FAIL ~/post_status 2>/dev/null && echo EVAL_FAIL > ~/eval_status || echo EVAL_DONE > ~/eval_status
