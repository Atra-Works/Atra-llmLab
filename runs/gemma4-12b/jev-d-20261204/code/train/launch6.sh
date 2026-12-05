#!/bin/bash
# run 6 launch on instance: rotate old logs, start DDP training, chain post_d.sh on SAVED (guarded by grep).
set -u; cd ~; mkdir -p aborted5; mv -f distill3.log lora-d3.log.jsonl aborted5/ 2>/dev/null; rm -rf aborted5/lora-d3-run5; mv lora-d3 aborted5/lora-d3-run5 2>/dev/null; rm -f post_status eval_status
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True D1_PROMPT=/home/ubuntu/prompt.py
sha256sum distill3_ddp6.py > distill3_ddp6.sha
(setsid nohup ~/vv/bin/torchrun --nproc_per_node 4 distill3_ddp6.py --data teacher_all.jsonl --base /home/ubuntu/hf-gemma --out /home/ubuntu/lora-d3 > distill3.log 2>&1 < /dev/null &)
(setsid nohup bash -c 'while ! grep -q -E "SAVED|ABORT|Traceback" ~/distill3.log; do sleep 30; done; grep -q SAVED ~/distill3.log && sleep 20 && bash ~/post_d.sh > ~/post_d.log 2>&1' > /dev/null 2>&1 < /dev/null &)
date -u +%T
