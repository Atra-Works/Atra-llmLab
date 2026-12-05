#!/bin/bash
# OPTIONAL Mac-side view of the M1 fleet (nothing depends on it): sync S3 outputs/state to qwen_teacher/out_s3/ and print status.
# Shell into a box without SSH:  AWS_PROFILE=research aws ssm start-session --target <instance-id> --region ap-northeast-1
# Any SSH: ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=6 ubuntu@<ip>
set -u; export AWS_PROFILE=${AWS_PROFILE:-research} AWS_REGION=ap-northeast-1
B=s3://atra-m1-teacher-<aws-account>; D=/Users/hayato/atra-private/gemma12b-strength/train/qwen_teacher/out_s3; mkdir -p $D
aws s3 sync $B/out/ $D/out/ --only-show-errors --exclude "*/*.log"
aws s3 sync $B/state/ $D/state/ --only-show-errors; aws s3 sync $B/ledger/ $D/ledger/ --only-show-errors
aws s3 sync $B/progress/ $D/progress/ --only-show-errors
python3 - "$D" <<'PY'
import json, os, sys, glob
D = sys.argv[1]; q = json.load(open(os.path.join(os.path.dirname(D), "chunks", "queue.json")))
ja = os.path.join(D, "..", "out_s3", "plan_ja.json")
done = {os.path.basename(p)[:-5] for p in glob.glob(f"{D}/state/done/*.json")}
claims = {os.path.basename(p)[:-5]: json.load(open(p))["owner"] for p in glob.glob(f"{D}/state/claims/*.json")}
by = {}
for c in q:
    s = "done" if c["name"] in done else ("claimed" if c["name"] in claims else "pending")
    by.setdefault(c["phase"], {}).setdefault(s, 0); by[c["phase"]][s] += 1
base = json.load(open(f"{D}/ledger/base.json"))["spent_usd"]
sess = sum(json.load(open(p))["elapsed_s"] / 3600 * json.load(open(p)).get("price", 3.0) for p in glob.glob(f"{D}/ledger/session_*.json"))
print(json.dumps({"phases": by, "phase_markers": sorted(os.path.basename(p) for p in glob.glob(f"{D}/state/PHASE_*")),
                  "halt": os.path.exists(f"{D}/state/HALT"), "spend_usd_approx": round(base + sess, 2),
                  "running_claims": {k: v for k, v in claims.items() if k not in done}}, indent=1))
PY
