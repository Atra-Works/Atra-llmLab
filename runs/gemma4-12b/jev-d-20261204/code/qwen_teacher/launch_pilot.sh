#!/bin/bash
# M1 pilot launcher (Mac side). PLAN_M1 §8 B3: ONE g6e.2xlarge (atra-teacher-qwen), cumulative spend ledger on the Mac.
#   bash launch_pilot.sh launch   ledger check -> reserve min(remaining, 3 h x price) -> start instance -> ship bundle -> run_pilot_box.sh
#   bash launch_pilot.sh status   status + progress
#   bash launch_pilot.sh fetch    copy results, close the ledger entry with the measured uptime, touch ~/fetched (box then shuts down),
#                                 rewrite PILOT_REPORT.md here with the ledger's remaining budget
# env: PRICE (USD per GPU-h, default 3.0; pilot report also shows 2.5), M1_K (4), M1_EFFORT (unset = xhigh), AWS_PROFILE (research)
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-research} AWS_REGION=${AWS_REGION:-ap-northeast-1}
PRICE=${PRICE:-3.0}; MAXH=3; NAME=atra-teacher-qwen
R=/Users/hayato/atra-private/gemma12b-strength; Q=$R/train/qwen_teacher; OUT=$Q/pilot_out
O=(-o StrictHostKeyChecking=no -o ConnectTimeout=15)
iid(){ aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" --query 'Reservations[].Instances[].InstanceId' --output text; }
ip(){ aws ec2 describe-instances --instance-ids "$1" --query 'Reservations[].Instances[].PublicIpAddress' --output text; }
CMD=${1:-status}

if [ "$CMD" = launch ]; then
  python3 $Q/ledger.py show | tail -1
  REM=$(python3 $Q/ledger.py remaining)
  CAP=$(python3 -c "print(f'{min($REM, $MAXH*$PRICE):.2f}')")
  python3 -c "import sys; sys.exit(0 if $CAP >= 0.5*$PRICE else 1)" || { echo "remaining budget \$$REM < 30 min of GPU: refusing"; exit 2; }
  ID=$(iid); [ -n "$ID" ] || { echo "no instance named $NAME"; exit 1; }
  ST=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[].Instances[].State.Name' --output text)
  [ "$ST" = stopped ] || { echo "instance $ID is $ST (expected stopped)"; exit 1; }
  python3 $Q/ledger.py open --instance $ID --price $PRICE --reserve $CAP --note "M1 pilot"
  tar czf /tmp/m1_bundle.tgz --exclude=__pycache__ --exclude=pilot_out --exclude=ledger.json -C $R -s ',^,gs/,' \
    train/prompt.py train/codegen train/qwen_teacher train/runs/jev/codegen_probe/probe_lib.py \
    train/runs/jev/d-20261204/teacher_all.jsonl train/runs/jev/p3t/p3_all.jsonl train/m1b/dset.jsonl train/m1b/pset.jsonl \
    gen gen_p3 gen_b
  aws ec2 start-instances --instance-ids $ID >/dev/null; aws ec2 wait instance-running --instance-ids $ID
  IP=$(ip $ID); echo "$ID $IP" > $Q/ip
  until ssh "${O[@]}" ubuntu@$IP true 2>/dev/null; do sleep 10; done
  scp -q "${O[@]}" /tmp/m1_bundle.tgz ubuntu@$IP:~/
  ssh "${O[@]}" ubuntu@$IP "rm -rf ~/gs && tar xzf m1_bundle.tgz && (setsid nohup env M1_K=${M1_K:-4} ${M1_EFFORT:+M1_EFFORT=$M1_EFFORT} \
    bash ~/gs/train/qwen_teacher/run_pilot_box.sh $PRICE $CAP $MAXH > ~/m1_run.log 2>&1 < /dev/null &)"
  echo "launched $ID $IP  boot cap \$$CAP (watcher: cap or ${MAXH} h)  $(date -u +%T)"
elif [ "$CMD" = status ]; then
  read ID IP < $Q/ip
  ssh "${O[@]}" ubuntu@$IP "cat ~/m1_status 2>/dev/null; cat ~/m1/smoke_check.json 2>/dev/null | tail -3; cat ~/m1/pilot.jsonl.progress.json 2>/dev/null; echo; uptime"
elif [ "$CMD" = fetch ]; then
  read ID IP < $Q/ip; mkdir -p $OUT
  scp -q "${O[@]}" "ubuntu@$IP:~/m1/*" "ubuntu@$IP:~/m1_status" "ubuntu@$IP:~/vllm.log" "ubuntu@$IP:~/serve_flags.txt" $OUT/ || true
  UP=$(ssh "${O[@]}" ubuntu@$IP "awk '{print \$1}' /proc/uptime")
  python3 $Q/ledger.py close --uptime-s $UP
  ssh "${O[@]}" ubuntu@$IP "touch ~/fetched"
  [ -s $OUT/pilot.jsonl ] && python3 $Q/pilot.py report --out $OUT/pilot.jsonl --report $Q/PILOT_REPORT.md --ledger $Q/ledger.json --price 2.5 3.0
  echo "fetched to $OUT; box shuts down within ~1 min (watcher)"
else
  echo "usage: $0 launch|status|fetch"; exit 1
fi
