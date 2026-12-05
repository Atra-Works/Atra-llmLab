#!/bin/bash
# d4 launch on instance (PLAN_UP §3 P2): rotate old logs, start DDP training (4x L40S). Pattern of launch7.sh.
# usage: bash launch_d4.sh            first launch (full LoRA targets, global clip only)
#        bash launch_d4.sh fallback   second launch, only after a guard ABORT (run-6 per-sample clip + run-7 LoRA exclusion)
#        bash launch_d4.sh smoke [N]  foreground OOM smoke test (default 3 steps; longest main + longest aux on rank 0 first), no save
# Expects in ~: distill4_ddp.py prompt.py teacher_all.jsonl train_cot.jsonl, optional teacher_p3.jsonl (teacher_think_p3.py output).
# No eval chain: post_d.sh is d3-specific (lora-d3 paths); a SAVED/ABORT watcher only writes ~/d4_status.
set -u; cd ~
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True D1_PROMPT=/home/ubuntu/prompt.py
MODE=${1:-main}; OUT=/home/ubuntu/lora-d4; LOG=~/distill4.log
D2=""; [ -s ~/teacher_p3.jsonl ] && D2="--data2 teacher_p3.jsonl"
ARGS="--data teacher_all.jsonl --cot train_cot.jsonl $D2 --base /home/ubuntu/hf-gemma"
sha256sum distill4_ddp.py prompt.py teacher_all.jsonl train_cot.jsonl $( [ -n "$D2" ] && echo teacher_p3.jsonl ) > distill4.sha
if [ "$MODE" = smoke ]; then
  ~/vv/bin/torchrun --nproc_per_node 4 distill4_ddp.py $ARGS --out /home/ubuntu/lora-d4-smoke --smoke ${2:-3} 2>&1 | tee ~/distill4_smoke.log
  rm -f /home/ubuntu/lora-d4-smoke.log.jsonl; exit
fi
EXTRA=""
if [ "$MODE" = fallback ]; then
  EXTRA="--fallback"; mkdir -p aborted_d4; mv -f $LOG $OUT.log.jsonl aborted_d4/ 2>/dev/null; rm -rf aborted_d4/lora-d4-run1; mv $OUT aborted_d4/lora-d4-run1 2>/dev/null
elif [ -e $OUT.log.jsonl ] || [ -e $OUT ]; then
  echo "refusing: $OUT(.log.jsonl) exists (first launch must start clean)"; exit 1
fi
rm -f ~/d4_status
(setsid nohup ~/vv/bin/torchrun --nproc_per_node 4 distill4_ddp.py $ARGS --out $OUT $EXTRA > $LOG 2>&1 < /dev/null &)
(setsid nohup bash -c "while ! grep -q -E 'SAVED|ABORT|Traceback' $LOG; do sleep 30; done; grep -o -m1 -E 'SAVED|ABORT|Traceback' $LOG > ~/d4_status" > /dev/null 2>&1 < /dev/null &)
date -u +%T
