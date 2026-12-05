#!/bin/bash
# Mac: bundle the code and upload to S3 (boxes pull it at every service start).
set -eu; R=/Users/hayato/atra-private/gemma12b-strength
tar czf /tmp/m1full_code.tgz --exclude=__pycache__ --exclude=inputs --exclude=out --exclude=chunks --exclude=pilot_out --exclude=ab2_out \
  --exclude=ledger.json --exclude=pilot_items.jsonl -C $R -s ',^,gs/,' train/qwen_teacher train/codegen train/prompt.py \
  train/runs/jev/codegen_probe/probe_lib.py gen gen_p3 gen_b
AWS_PROFILE=${AWS_PROFILE:-research} aws s3 cp /tmp/m1full_code.tgz s3://atra-m1-teacher-<aws-account>/code/m1full_code.tgz --only-show-errors
echo pushed $(ls -la /tmp/m1full_code.tgz | awk '{print $5}') bytes
