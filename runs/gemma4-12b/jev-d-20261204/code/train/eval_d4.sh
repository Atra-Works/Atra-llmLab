#!/bin/bash
# d4 eval only (PLAN_UP §10): convert, then d4 arm per dataset on separate GPUs (eval_d.sh flags/harness unchanged). Writes ~/post_status.
set -u; cd ~; rm -f ~/post_status; fail(){ echo "FAIL_$1" >> ~/post_status; echo "FAIL_$1"; }
health(){ for i in $(seq 1 200); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
rows_ok(){ python3 -c "import json,sys;n=sum(1 for _ in open('$2'));r=[json.loads(l) for l in open('$1')];e=sum('error' in x for x in r);ids=len({x['id'] for x in r});print('$1',len(r),ids,e);sys.exit(0 if ids==n and len(r)==n and e<=0.005*n else 1)"; }
NP=16; LS=~/llama.cpp/build/bin/llama-server; export D1_PROMPT=/home/ubuntu/prompt.py
~/vv/bin/python ~/llama.cpp/convert_lora_to_gguf.py /home/ubuntu/lora-d4 --base /home/ubuntu/hf-gemma --outtype f16 --outfile /home/ubuntu/lora-d4-f16.gguf > convert4.log 2>&1 || { fail convert; exit 1; }
sha256sum lora-d4-f16.gguf > lora-d4-f16.sha
one(){ local ds=$1 gpu=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf --lora ~/lora-d4-f16.gguf --lora-init-without-apply -ngl 99 -c $((NP*20000)) -np $NP -fa on --seed 0 --port $port > ev4_${ds}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP; return 1; }
  python3 -c "import sys;r=open('${ds}_eval.jsonl').readlines();[open(f'in4_${ds}.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"; rm -f out_d4_${ds}.*
  for pass in 1 2; do
    [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='out_d4_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
    local pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python student_probs.py http://<ip>:$port in4_${ds}.$k out_d4_${ds}.$k --scale 1 --lora-id 0 >> sp4_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
  done
  cat out_d4_${ds}.* > d4_${ds}.jsonl; rows_ok d4_${ds}.jsonl ${ds}_eval.jsonl || fail rows_d4_${ds}; kill $SP; }
ho(){ local gpu=$1 port=$2 loras=$3; shift 3   # held-out P3 families (zero-shot check, PLAN_UP §8.3): remaining args = name:lora_id:scale
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf $loras --lora-init-without-apply -ngl 99 -c $((NP*20000)) -np $NP -fa on --seed 0 --port $port > evh_${gpu}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP; return 1; }
  python3 -c "import sys;r=open('p3_heldout_eval.jsonl').readlines();[open(f'inh.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"
  for spec in "$@"; do IFS=: read nm id sc <<< "$spec"; rm -f outh_${nm}.*
    for pass in 1 2; do
      [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='outh_${nm}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
      local pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python student_probs.py http://<ip>:$port inh.$k outh_${nm}.$k --scale $sc --lora-id $id >> sph_${nm}.err 2>&1 & pids="$pids $!"; done; wait $pids
    done; cat outh_${nm}.* > ${nm}_p3_heldout.jsonl; rows_ok ${nm}_p3_heldout.jsonl p3_heldout_eval.jsonl || fail rows_${nm}_heldout; done
  kill $SP; }
one od_even 0 8412 & A=$!; one dev3_even 1 8413 & B=$!
ho 2 8414 "--lora $HOME/lora-d4-f16.gguf" d4:0:1 & C=$!
ho 3 8415 "--lora $HOME/lora-d2-f16.gguf --lora $HOME/lora-d3-f16.gguf" d2:0:1 d3:1:1 base:0:0 & D=$!
wait $A $B $C $D
grep -q FAIL ~/post_status 2>/dev/null && echo POST_FAIL >> ~/post_status || echo POST_DONE >> ~/post_status
