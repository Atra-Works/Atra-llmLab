# Phase D execution plan (PLAN_JEV v4 §4-D) — 2026-12-04, rev 2 (audit rev1 FAIL: B1–B4 addressed; rev2 PASS, non-blocking notes applied)

## 0. Facts established (local, no AWS)
- Teacher: r0..r6 = 15,643 rows, error 0. Stop rule 15,643 >= 12,000 PASS.
- Contamination: 0 ID overlap, 0 exact state+question overlap vs od_even/od_odd/dev3_even/dev3_odd/dev3_all. PASS.
- Duplicate IDs: 27 groups / 32 extra rows, all b.usecase.*. Verified (audit B2): every group is distinct items — 22 differ in input,
  the rest are option-order permutations of one scenario (criteria order differs; gold index and t_think agree per copy,
  e.g. ai_suit-824ffd409a gold 2/t_think argmax 2 vs gold 0/argmax 0). No conflicting labels exist.
- dev3_even.jsonl: 604 lines / 590 unique IDs (colliding IDs, different inputs). File untouched (FROZEN sha fd59294d…).
- distill3.py does not key on id; hparams hard-coded.

## 1. Data decision (rev 2)
- **Keep all 15,643 rows** (no dedup; all duplicate-ID rows are valid distinct items). teacher_all.jsonl = cat r0..r6 in order.
- Manifest records: dup-ID groups list, classification (input-collision / option-permutation), "no rows dropped".
- Re-verify on merged file: 15,643 rows, 0 error, 0 eval overlap, sha256.

## 2. Budget projection and gate (audit B1)
- Price $3.25168/h -> $20 = 6.15 h. Reserve: stop/collect 0.15 h; convert 0.15 h; eval 4 arms × (server start ~3 min + ~1,779 items at 16 slots) ≈ 0.5 h;
  instance start+setup+transfer+weight load ≈ 0.3 h. -> training must finish in ≤ 5.0 h -> ≤ 4.6 s/step for ceil(15,643·2/8)=3,911 steps.
- d2 reference: ~12.7 s/step (7,604 s at step 600) but each d2 step also trained 2 aux thought-channel examples (full-sequence CE over long
  traces; distill2.py:42,47). d3 = 8 × 1-token KL (logits_to_keep=1, distill3.py:85), so d2 is not a valid estimate; feasibility is UNKNOWN
  ex ante, plausibly 2–8 s/step ($11–$37 for training).
- **Pre-registered probe gate (the only spend before a feasibility verdict):** start instance, launch the real training run
  (the same command that would complete), read steps 1–40 timing from lora-d3.log.jsonl (field 's'). Projection
  P = elapsed_$ + (3,911 − step)·(s/step over steps 11–40)·$/h + $3.25 (convert+eval+stop reserve).
  Also log projection from steps 1–40 as cross-check. If P > $19.0 → kill training, stop instance, verify stopped, report to PM (probe spend expected ≤ $1.5). No shrinking, no hparam change.
  If P ≤ $19.0 → let the same run continue (no restart). Re-check projection every 30 min; same abort rule.
- Retrain budget: the single allowed retrain happens only if it also fits under $20 by the same projection; else stop and report.
- A gate abort or watchdog kill = budget stop → report to PM at first abort (no self re-probe, not a retrain trigger). Watchdog on instance: training launched under `timeout` set to the remaining budgeted hours; local side records $ at each step.

## 3. Pre-flight (local)
- sha256 verify vs FROZEN_JEV.txt: distill3.py, jev_targets.py, prompt.py; lora-d2 1709dc13…; od_even, dev3_even; run test_jev_targets.py if present.
- Eval-only copies with id := f"{id}#r{row:04d}" (row = 0-based line index); other fields identical. Same copies used for both arms.

## 4. AWS
- Start <instance-id> (aws-mcp, profile research, ap-northeast-1). Verify ~/hf-gemma, ~/gemma-q4.gguf sha 93567e57…, llama-server binary,
  convert_lora_to_gguf.py, GPU idle, disk. Missing → stop instance, report.
- Transfer files + sha check remotely.
- Train exactly: D1_PROMPT=/home/ubuntu/prompt.py ~/vv/bin/python distill3.py --data teacher_all.jsonl --base /home/ubuntu/hf-gemma --out /home/ubuntu/lora-d3 > distill3.log 2>&1
- Retrain trigger (bug/divergence only): crash (non-zero exit other than 3), NaN/inf loss. distill3's own exit 3 (mass<0.5 ×5) is a
  deterministic failure → STOP and report, not retrain. Retrain (if any) goes to fresh --out /home/ubuntu/lora-d3r (log not mixed).
  Final checkpoint only.

## 5. Convert
- ~/vv/bin/python ~/llama.cpp/convert_lora_to_gguf.py /home/ubuntu/lora-d3 --base /home/ubuntu/hf-gemma --outtype f16 --outfile lora-d3-f16.gguf (same as train_d2.sh:7).

## 6. Eval (audit B3: one adapter per server, as eval_remote.sh:5)
- Server A: llama-server -m gemma-q4.gguf --lora lora-d2-f16.gguf --lora-init-without-apply -ngl 99 -c 320000 -np 16 -fa on --seed 0 (eval_remote.sh flags).
  student_probs.py --scale 1 --lora-id 0 on od_even_eval, dev3_even_eval. Kill server A.
- Server B: identical flags with --lora lora-d3-f16.gguf only. Same two sets, explicit --lora-id 0. Kill.
- Harness check: d2 OD EVEN in-session vs runs/phase1b/od_d2.jsonl (join on id with #r stripped): argmax agreement must be ≥ 99%;
  else abort eval (harness drift) and report — no gate computed.
- Errors: after each arm, drop error rows from the output file, wait 30 s, rerun the client once (resume fills only missing ids).
  Remaining errors count as wrong in that arm (PLAN_PHASE3 wording). >0.5% errors in any arm → abort and report.
- T_d3: calibrate.py d3_od_even.jsonl --save T_d3.json (unchanged Phase-3 procedure: crc32 cal half, NLL fit), (with #r ids crc32 splits ≈589 cal/586 test; raw OD EVEN ids are all crc-even), run and sha'd BEFORE
  the gate script. d2 T = 0.96 fixed. Accuracy is argmax (T-invariant); T only enters the non-gating calibration report (ECE15/NLL/Brier).

## 7. Statistics (audit B4)
- diff = acc(d3) − acc(d2), paired by #r row id, n = full set.
- Pair key (pre-registered now, before any result): OD EVEN items of templates negation_pair_gen / option_order / perturb_pair with
  identical canonical state (json.dumps(state, sort_keys=True)) within template form one pair group (found: 11 + 13 pairs; perturb_pair 0 —
  partners in ODD). Groups resampled as units within template stratum; all other items singletons. dev3 EVEN: 0 shared-state groups.
  Label: "pair groups reconstructed by state key; perturb_pair partners not in EVEN (partially verified)".
- Template-stratified paired bootstrap, 10,000, random.Random(0), percentile 2.5/97.5; per-stratum n reported (dev3: 17 templates, small strata
  noted). Exact McNemar reported (non-gating).
- Decision on CI lower bounds: both ≥ +6pp PASS; both ≥ +3 and one < +6 PASS-12B-only; any < +3 STOP → decision.json.

## 8. Save / shutdown
- train/runs/jev/d-20261204/: teacher_all.jsonl, distill3.log, lora-d3.log.jsonl, lora-d3.targets.json, lora-d3-f16.gguf, T_d3.json,
  4 eval JSONLs, harness_check.json, bootstrap.json, decision.json, manifest.json (sha256 all inputs/scripts/outputs, config, timings, $), PLAN_D.md.
- Stop instance on every path (success, abort, error); verify 'stopped' via DescribeInstances.
- Not touched: dev3 ODD, OD ODD, public JevBench.

## 9. Report: verdict, acc/diff/CI per set, kept 15,643 / dropped 0, think-target ratio (distill3 "think_targets"), train time, $, stop confirmation.
