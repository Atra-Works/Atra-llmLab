#!/bin/bash
# M1 full run, ON each box (started by fleet.py at every boot): self-stop watcher + INT4 vLLM (prefix caching ON, best measured).
# Watcher: shuts down when this boot's uptime x price >= ~/cap_usd (written and raised by fleet.py within the Mac ledger),
#          or ~/stop_after_idle exists and no job has run for 20 min, or uptime >= MAXH hours.
# usage: bash box_init.sh <usd_per_hour> <max_hours>
set -u; cd ~
PRICE=${1:?}; MAXH=${2:-48}; Q=$HOME/gs/train/qwen_teacher; mkdir -p ~/jobs
pgrep -f "[m]1full_watcher" >/dev/null || (setsid nohup bash -c "
  # m1full_watcher
  idle=0
  while true; do
    up=\$(awk '{print \$1}' /proc/uptime); cap=\$(cat ~/cap_usd 2>/dev/null || echo 0)
    if awk -v u=\$up -v p=$PRICE -v c=\$cap -v m=$MAXH 'BEGIN{exit !(u/3600*p>=c || u>=m*3600)}'; then
      echo \"STOP cap/maxh uptime \$up cap \$cap \$(date -u +%FT%TZ)\" >> ~/jobs/watcher.log; break; fi
    if pgrep -f '[t]eacher.py' >/dev/null; then idle=0; else idle=\$((idle+1)); fi
    if [ -f ~/stop_after_idle ] && [ \$idle -ge 20 ]; then echo \"STOP idle \$(date -u +%FT%TZ)\" >> ~/jobs/watcher.log; break; fi
    sleep 60
  done; sudo shutdown -h now" > /dev/null 2>&1 < /dev/null &)
if ! curl -s -m 3 localhost:8000/v1/models | grep -q qwen; then
  MODEL=/home/ubuntu/int4 PREFIX_CACHE=1 MAX_SEQS=128 MAX_BATCHED=8192 bash $Q/serve.sh > ~/jobs/serve.log 2>&1
fi
curl -s -m 3 localhost:8000/v1/models | grep -q qwen && echo SERVER_UP || echo SERVER_FAIL
