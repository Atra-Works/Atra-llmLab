#!/bin/bash
# d3 single-factor ablation launch on instance (pattern of launch7.sh / launch_d4.sh): rotate logs, start DDP training (4x L40S),
# chain eval_abl.sh NAME on SAVED, self-stop (selfstop.sh pattern: final status -> wait <= 60 min for ~/fetched -> shutdown).
# usage: bash launch_abl.sh NAME [FLAGS...]     e.g.  bash launch_abl.sh a1 --ce 0.3 | a2 --aux | a3 --epochs 1
#   --aux adds "--cot train_cot.jsonl" (+ "--data2 teacher_p3.jsonl" if present) automatically.
#   SELFSTOP=0 bash launch_abl.sh ...   disables the shutdown (e.g. to run several ablations back to back on one instance).
# Expects in ~: distill3_abl.py jev_targets.py prompt.py teacher_all.jsonl eval_abl.sh student_probs.py (+ train_cot.jsonl for --aux).
# Outputs: /home/ubuntu/lora-abl-NAME(.log.jsonl, .targets.json), ~/distill_abl_NAME.log, status ~/abl_NAME_status (eval: ~/post_status_NAME).
set -u; cd ~
NAME=${1:?NAME}; shift; FLAGS="$*"; OUT=/home/ubuntu/lora-abl-$NAME; LOG=~/distill_abl_$NAME.log; ST=~/abl_${NAME}_status
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True D1_PROMPT=/home/ubuntu/prompt.py
EXTRA=""; case " $FLAGS " in *" --aux "*) EXTRA="--cot train_cot.jsonl"; [ -s ~/teacher_p3.jsonl ] && EXTRA="$EXTRA --data2 teacher_p3.jsonl";; esac
# rotate: previous attempt of the same NAME -> aborted_abl/NAME-<time>/
if [ -e $OUT ] || [ -e $OUT.log.jsonl ] || [ -e $LOG ]; then
  D=aborted_abl/$NAME-$(date -u +%m%d%H%M%S); mkdir -p $D; mv -f $LOG $OUT.log.jsonl $OUT.targets.json $D/ 2>/dev/null; mv $OUT $D/ 2>/dev/null
fi
rm -f $ST ~/post_status_$NAME ~/fetched
sha256sum distill3_abl.py jev_targets.py prompt.py teacher_all.jsonl $( [ -n "$EXTRA" ] && echo train_cot.jsonl; [[ "$EXTRA" == *data2* ]] && echo teacher_p3.jsonl ) > distill_abl_$NAME.sha
echo "flags: $FLAGS $EXTRA" >> distill_abl_$NAME.sha
(setsid nohup ~/vv/bin/torchrun --nproc_per_node 4 distill3_abl.py --data teacher_all.jsonl --base /home/ubuntu/hf-gemma --out $OUT $FLAGS $EXTRA > $LOG 2>&1 < /dev/null &)
# chain + self-stop watcher
cat > ~/abl_watch_$NAME.sh <<W
#!/bin/bash
while ! grep -q -E 'SAVED|ABORT|Traceback' $LOG; do sleep 30; done
if grep -q SAVED $LOG; then echo TRAIN_SAVED > $ST; sleep 20; bash ~/eval_abl.sh $NAME > ~/eval_abl_$NAME.log 2>&1; tail -1 ~/post_status_$NAME >> $ST
else grep -o -m1 -E 'ABORT|Traceback' $LOG | sed 's/^/TRAIN_/' > $ST; fi
echo READY_FOR_FETCH >> $ST
[ "${SELFSTOP:-1}" = 0 ] && exit 0
for i in \$(seq 1 120); do [ -f ~/fetched ] && break; sleep 30; done
sudo shutdown -h now
W
(setsid nohup bash ~/abl_watch_$NAME.sh > /dev/null 2>&1 < /dev/null &)
date -u +%T
