#!/bin/bash
# ON the box (started by launch_pilot.sh): self-stop watcher -> serve.sh -> smoke.sh (gate) -> pilot.py run (500 items).
# usage: bash run_pilot_box.sh <usd_per_hour> <boot_cap_usd> <max_hours>
# Watcher (setsid, independent of the job): shuts down when this boot's uptime x price >= boot cap (= remaining M1 budget from the
# Mac ledger) OR uptime >= max hours, whatever the status; after a final status it waits <= 60 min for ~/fetched, then shuts down.
# Status (~/m1_status): M1P_DONE | M1P_GATE_FAIL | M1P_SMOKE_FAIL | M1P_FAIL_* | M1P_CAP_STOP
set -u; cd ~
PRICE=${1:?price}; CAP=${2:?boot cap usd}; MAXH=${3:-3}; PY=$HOME/vv/bin/python; Q=$HOME/gs/train/qwen_teacher; W=$HOME/m1
FINAL='M1P_DONE|M1P_SMOKE_FAIL|M1P_FAIL|M1P_CAP_STOP|M1P_GATE_FAIL'
mkdir -p $W; rm -f ~/m1_status ~/fetched; status(){ echo "$1 $(date -u +%FT%TZ)" | tee -a ~/m1_status; }
export D1_PROMPT=$HOME/gs/train/prompt.py
(setsid nohup bash -c "
  waited=0
  while true; do
    up=\$(awk '{print \$1}' /proc/uptime)
    if awk -v u=\$up -v p=$PRICE -v c=$CAP -v m=$MAXH 'BEGIN{exit !(u/3600*p>=c || u>=m*3600)}'; then
      grep -q -E '$FINAL' ~/m1_status 2>/dev/null || echo \"M1P_CAP_STOP watcher uptime \$up\" >> ~/m1_status
      break
    fi
    if grep -q -E '$FINAL' ~/m1_status 2>/dev/null; then
      [ -f ~/fetched ] && break; waited=\$((waited+1)); [ \$waited -ge 60 ] && break
    fi
    sleep 60
  done; sudo shutdown -h now" > /dev/null 2>&1 < /dev/null &)
cleanup(){ grep -q -E "$FINAL" ~/m1_status 2>/dev/null || status M1P_FAIL_exit; }
trap cleanup EXIT
sha256sum $Q/*.py $Q/*.sh $HOME/gs/train/prompt.py $HOME/gs/train/codegen/*.py $HOME/gs/train/codegen/grammar_p.gbnf > $W/code.sha
bash $Q/serve.sh > $W/serve.log 2>&1 || { status M1P_FAIL_serve; exit 1; }
bash $Q/smoke.sh > $W/smoke_run.log 2>&1 || { status M1P_SMOKE_FAIL; exit 1; }
$PY $Q/pilot.py run --out $W/pilot.jsonl --report $W/PILOT_REPORT.md --n 500 --k ${M1_K:-4} --workers ${M1_WORKERS:-32} \
  ${M1_EFFORT:+--effort $M1_EFFORT} > $W/pilot.log 2>&1; RC=$?
case $RC in 0) ;; 3|4) status "M1P_GATE_FAIL rc=$RC (report written; watcher shuts down after fetch / 60 min)"; exit 1;;
  *) status "M1P_FAIL_pilot rc=$RC"; exit 1;; esac
status M1P_DONE
