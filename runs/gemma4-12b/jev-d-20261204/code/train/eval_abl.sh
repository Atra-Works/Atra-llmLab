#!/bin/bash
# ablation eval (copy of eval_d4.sh, parameterised): convert lora-abl-NAME, 1-token eval on od_even + dev3_even + p3_heldout_eval.jsonl
# (student_probs.py, same llama-server flags). usage: bash eval_abl.sh NAME. Writes abl-NAME_{od_even,dev3_even,p3_heldout}.jsonl and
# ~/post_status_NAME (POST_DONE | POST_FAIL with FAIL_* lines).
set -u; cd ~; NAME=${1:?NAME}; TAG=abl-$NAME; PS=~/post_status_$NAME; rm -f $PS; fail(){ echo "FAIL_$1" >> $PS; echo "FAIL_$1"; }
health(){ for i in $(seq 1 200); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
rows_ok(){ python3 -c "import json,sys;n=sum(1 for _ in open('$2'));r=[json.loads(l) for l in open('$1')];e=sum('error' in x for x in r);ids=len({x['id'] for x in r});print('$1',len(r),ids,e);sys.exit(0 if ids==n and len(r)==n and e<=0.005*n else 1)"; }
NP=16; LS=~/llama.cpp/build/bin/llama-server; export D1_PROMPT=/home/ubuntu/prompt.py; GG=/home/ubuntu/lora-$TAG-f16.gguf
~/vv/bin/python ~/llama.cpp/convert_lora_to_gguf.py /home/ubuntu/lora-$TAG --base /home/ubuntu/hf-gemma --outtype f16 --outfile $GG > convert_$TAG.log 2>&1 || { fail convert; echo POST_FAIL >> $PS; exit 1; }
sha256sum $GG > lora-$TAG-f16.sha
one(){ local ds=$1 gpu=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf --lora $GG --lora-init-without-apply -ngl 99 -c $((NP*20000)) -np $NP -fa on --seed 0 --port $port > ev_${TAG}_${ds}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP; return 1; }
  python3 -c "import sys;r=open('${ds}_eval.jsonl').readlines();[open(f'in_${TAG}_${ds}.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"; rm -f out_${TAG}_${ds}.*
  for pass in 1 2; do
    [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='out_${TAG}_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
    local pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python student_probs.py http://<ip>:$port in_${TAG}_${ds}.$k out_${TAG}_${ds}.$k --scale 1 --lora-id 0 >> sp_${TAG}_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
  done
  cat out_${TAG}_${ds}.* > ${TAG}_${ds}.jsonl; rows_ok ${TAG}_${ds}.jsonl ${ds}_eval.jsonl || fail rows_${TAG}_${ds}; kill $SP; }
ho(){ local gpu=$1 port=$2 ds=p3_heldout   # held-out P3 families (zero-shot), input p3_heldout_eval.jsonl
  CUDA_VISIBLE_DEVICES=$gpu $LS -m ~/gemma-q4.gguf --lora $GG --lora-init-without-apply -ngl 99 -c $((NP*20000)) -np $NP -fa on --seed 0 --port $port > ev_${TAG}_${ds}_llama.log 2>&1 &
  local SP=$!; health $port || { fail server_$port; kill $SP; return 1; }
  python3 -c "import sys;r=open('p3_heldout_eval.jsonl').readlines();[open(f'in_${TAG}_${ds}.{k}','w').writelines(r[k::$NP]) for k in range($NP)]"; rm -f out_${TAG}_${ds}.*
  for pass in 1 2; do
    [ $pass = 2 ] && { for k in $(seq 0 $((NP-1))); do python3 -c "import json;p='out_${TAG}_${ds}.$k';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done; sleep 30; }
    local pids=""; for k in $(seq 0 $((NP-1))); do ~/vv/bin/python student_probs.py http://<ip>:$port in_${TAG}_${ds}.$k out_${TAG}_${ds}.$k --scale 1 --lora-id 0 >> sp_${TAG}_${ds}.err 2>&1 & pids="$pids $!"; done; wait $pids
  done
  cat out_${TAG}_${ds}.* > ${TAG}_${ds}.jsonl; rows_ok ${TAG}_${ds}.jsonl p3_heldout_eval.jsonl || fail rows_${TAG}_${ds}; kill $SP; }
one od_even 0 8412 & A=$!; one dev3_even 1 8413 & B=$!; ho 2 8414 & C=$!
wait $A $B $C
grep -q FAIL $PS 2>/dev/null && echo POST_FAIL >> $PS || echo POST_DONE >> $PS
