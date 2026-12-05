#!/bin/bash
# C1 program-data generation on ONE multi-GPU instance (PLAN_CODE rev 3 C1; cap $25). Cloud-side; not run locally.
# usage (on the instance):  bash launch_c1.sh <n_gpus> <usd_per_hour> <dec_lora_gguf> <dec_lora_scale>     (all required)
#   e.g. bash launch_c1.sh 4 7.50 ~/lora-d3-f16.gguf 1
# Layout expected under ~/gs (mirror of the repo, made locally with the tar line below), plus ~/gemma-q4.gguf and the LoRA gguf:
#   ~/gs/train/{prompt.py,codegen/*,runs/jev/codegen_probe/probe_lib.py,runs/jev/d-20261204/teacher_all.jsonl,
#              runs/jev/p3t/p3_all.jsonl,runs/jev/b_clean.jsonl}  ~/gs/{gen,gen_p3,gen_b}  (generators: A2 meta regeneration)
#   local:  cd /Users/hayato/atra-private/gemma12b-strength && tar czf /tmp/c1_bundle.tgz --exclude=__pycache__ \
#             -s ',^,gs/,' train/prompt.py train/codegen train/runs/jev/codegen_probe/probe_lib.py \
#             train/runs/jev/d-20261204/teacher_all.jsonl train/runs/jev/p3t/p3_all.jsonl train/runs/jev/b_clean.jsonl gen gen_p3 gen_b
# Each GPU: llama-server (base Q4_0 gguf + decision LoRA, -np 32), one gen_programs.py shard. Base sampling = LoRA scale 0.
# Spend ledger: ~/c1/spend_<boot_id> = this boot's uptime x price, refreshed every minute; cumulative spend = sum over all boots
#   (survives reboot / resume).
# Stops:
#   (1) projection: once >= 500 NEW rows exist since this launch's T0 (rows present at T0 are not counted in the rate),
#       spend + remaining rows at the measured rate > cap -> kill, C1_PROJECTION_STOP;
#   (2) cap: cumulative spend >= cap -> C1_CAP_STOP, checked every minute in EVERY phase (generation, retry, placebo, build_sft);
#   (3) watcher (independent, setsid): shuts down when cumulative spend >= cap OR this boot's uptime >= 3 h, whatever the status;
#       after a final status it waits up to 60 min for ~/fetched, then shuts down (selfstop.sh pattern).
#   trap EXIT: kills servers/workers and writes C1_FAIL_exit unless a final status is already set.
# Status lines go to ~/c1_status: C1_DONE | C1_FAIL_* | C1_PROJECTION_STOP | C1_CAP_STOP | C1_A4_LEAKY | C1_STOP_RULE.
set -u; cd ~
NG=${1:?n_gpus}; PRICE=${2:?usd_per_hour}; LORA=${3:?decision LoRA gguf (required)}; DSC=${4:?decision LoRA scale (required)}
CAP=${C1_CAP:-25}; MAXH=${C1_MAX_HOURS:-3}; NP=32; K=8; LS=~/llama.cpp/build/bin/llama-server; PY=~/vv/bin/python; CG=~/gs/train/codegen
FINAL='C1_DONE|C1_FAIL|C1_PROJECTION_STOP|C1_CAP_STOP|C1_A4_LEAKY|C1_STOP_RULE'
export D1_PROMPT=$HOME/gs/train/prompt.py
mkdir -p ~/c1; rm -f ~/c1_status; status(){ echo "$1" | tee -a ~/c1_status; }
is_final(){ grep -q -E "$FINAL" ~/c1_status 2>/dev/null; }
health(){ for i in $(seq 1 300); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
BOOT=$(cat /proc/sys/kernel/random/boot_id)
meter(){ awk -v p=$PRICE '{printf "%.4f\n", $1/3600*p}' /proc/uptime > ~/c1/spend_$BOOT; }
cost_now(){ meter; cat ~/c1/spend_* | awk '{s+=$1} END{printf "%.2f", s}'; }
over_cap(){ awk -v x=$(cost_now) -v c=$CAP 'BEGIN{exit !(x>=c)}'; }
[ -s $LORA ] || { echo "missing $LORA"; exit 1; }
over_cap && { echo "cumulative spend \$$(cost_now) already >= \$$CAP"; exit 2; }
sha256sum ~/gemma-q4.gguf $LORA $CG/*.py $CG/grammar_p.gbnf > ~/c1/c1.sha

# ---- watcher: hard cap / 3 h max regardless of status; after a final status wait <= 60 min for ~/fetched; then shutdown
(setsid nohup bash -c "
  spend(){ awk -v p=$PRICE '{printf \"%.4f\n\", \$1/3600*p}' /proc/uptime > ~/c1/spend_$BOOT; cat ~/c1/spend_* | awk '{s+=\$1} END{print s}'; }
  waited=0
  while true; do
    s=\$(spend); up=\$(awk '{print \$1}' /proc/uptime)
    if awk -v x=\$s -v c=$CAP -v u=\$up -v m=$MAXH 'BEGIN{exit !(x>=c || u>=m*3600)}'; then
      grep -q -E '$FINAL' ~/c1_status 2>/dev/null || echo \"C1_CAP_STOP watcher spend \$s uptime \$up\" >> ~/c1_status
      break
    fi
    if grep -q -E '$FINAL' ~/c1_status 2>/dev/null; then
      [ -f ~/fetched ] && break; waited=\$((waited+1)); [ \$waited -ge 60 ] && break
    fi
    sleep 60
  done; sudo shutdown -h now" > /dev/null 2>&1 < /dev/null &)

# ---- cleanup on any exit
SPIDS=""; WPIDS=""
cleanup(){ kill $WPIDS $SPIDS 2>/dev/null; is_final || status "C1_FAIL_exit"; }
trap cleanup EXIT

# ---- servers
for g in $(seq 0 $((NG-1))); do
  CUDA_VISIBLE_DEVICES=$g $LS -m ~/gemma-q4.gguf --lora $LORA --lora-init-without-apply -ngl 99 -c $((NP*9000)) -np $NP -fa on \
    --seed 0 --port $((8500+g)) > ~/c1/llama_$g.log 2>&1 & SPIDS="$SPIDS $!"
done
for g in $(seq 0 $((NG-1))); do health $((8500+g)) || { status C1_FAIL_server_$g; exit 1; }; done
$PY -c "import sys; sys.path.insert(0,'$CG'); import pool; p=pool.load_pool(); c=pool.cap200_ids(p); print(len(p)-len(c))" > ~/c1/n_items \
  || { status C1_FAIL_pool; exit 1; }
NTOT=$(cat ~/c1/n_items); echo "items to generate: $NTOT  cumulative spend so far: \$$(cost_now)"

done_items(){ cat ~/c1/gen_*.jsonl 2>/dev/null | wc -l; }
# wait for the given pids, enforcing the cap every minute (and the projection when PROJ_ARMED=1)
PROJ_ARMED=0
wait_capped(){ local pids="$*"
  while true; do
    local alive=0; for p in $pids; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive = 0 ] && return 0
    sleep 60
    local spent=$(cost_now)
    if over_cap; then kill $pids 2>/dev/null; status "C1_CAP_STOP spent \$$spent"; exit 2; fi
    if [ $PROJ_ARMED = 1 ]; then
      local n=$(done_items) now=$(date +%s); local new=$((n-N0))
      if [ $new -ge 500 ]; then
        local PROJ=$(awk -v new=$new -v n=$n -v tot=$NTOT -v dt=$((now-T0)) -v p=$PRICE -v s=$spent 'BEGIN{r=new/dt; printf "%.2f", s+(tot-n)/r/3600*p}')
        echo "{\"rows_at_T0\":$N0,\"new_rows\":$new,\"sec\":$((now-T0)),\"items_per_h\":$(awk -v n=$new -v d=$((now-T0)) 'BEGIN{printf "%.0f", n/d*3600}'),\"spent\":$spent,\"projected_total\":$PROJ,\"cap\":$CAP}" | tee ~/c1/projection.json
        PROJ_ARMED=0
        if awk -v x=$PROJ -v c=$CAP 'BEGIN{exit !(x>c)}'; then
          kill $pids 2>/dev/null; status "C1_PROJECTION_STOP projected \$$PROJ > \$$CAP (reduce items, not samples, with PM OK)"; exit 2
        fi
      fi
    fi
  done; }

run_shards(){ WPIDS=""
  for g in $(seq 0 $((NG-1))); do
    $PY $CG/gen_programs.py run --url http://<ip>:$((8500+g)) --out ~/c1/gen_$g.jsonl --shard $g/$NG --k $K --temp 0.7 \
      --n-predict 140 --dec-lora-id 0 --dec-lora-scale $DSC --margin 0.2 --tau-max 0.95 --slots $NP --workers 12 --log-every 50 \
      >> ~/c1/gen_$g.log 2>&1 & WPIDS="$WPIDS $!"
  done; }

# ---- phase 1: generation (resumable; projection rate from rows added since T0 only)
N0=$(done_items); T0=$(date +%s); PROJ_ARMED=1
[ $((NTOT-N0)) -lt 500 ] && PROJ_ARMED=0
run_shards; wait_capped $WPIDS
# ---- phase 2: one retry pass for errored rows
for g in $(seq 0 $((NG-1))); do [ -f ~/c1/gen_$g.jsonl ] && $PY -c "import json;p='$HOME/c1/gen_$g.jsonl';r=[l for l in open(p) if 'error' not in json.loads(l)];open(p,'w').writelines(r)"; done
PROJ_ARMED=0; run_shards; wait_capped $WPIDS
n=$(done_items); echo "generated rows: $n / $NTOT  spend: \$$(cost_now)"
[ "$n" -ge $((NTOT*995/1000)) ] || echo "C1_WARN_rows $n/$NTOT" | tee -a ~/c1/warnings

# ---- phase 3: A4 placebo audit (500 accepted pairs; leaky -> stop)
$PY $CG/gen_programs.py placebo --url http://<ip>:8500 --gen "$HOME/c1/gen_*.jsonl" --out ~/c1/placebo.jsonl --n 500 --seed 0 \
  --dec-lora-id 0 --dec-lora-scale $DSC --margin 0.2 --workers 32 > ~/c1/placebo.log 2>&1 & WPIDS=$!
wait_capped $WPIDS; wait $WPIDS; rc=$?
kill $SPIDS 2>/dev/null; SPIDS=""
[ $rc = 3 ] && { status C1_A4_LEAKY; exit 3; }
[ $rc = 0 ] || { status C1_FAIL_placebo; exit 1; }
# ---- phase 4: SFT data + statistics
$PY $CG/build_sft.py --gen "$HOME/c1/gen_*.jsonl" --out ~/c1/sft_pg1.jsonl --placebo-summary ~/c1/placebo.jsonl.summary.json \
  > ~/c1/build_sft.log 2>&1 & WPIDS=$!
wait_capped $WPIDS; wait $WPIDS; rc=$?
[ $rc = 2 ] && { status C1_STOP_RULE; exit 2; }
[ $rc = 0 ] || { status C1_FAIL_build_sft; exit 1; }
status "C1_DONE spend \$$(cost_now)"
