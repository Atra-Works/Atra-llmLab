# PLAN_JEV v5 addendum + overnight schedule (2026-12-04 02:45 → 10:00 JST) — rev 3 (run-4 divergence -> D-amend §1b)

PLAN_JEV v4 gates, sets and decision table are UNCHANGED. This addendum (a) makes D's training succeed, (b) adds post-D levers
toward board #1, each with its own EVEN-only gate, (c) schedules work until 10:00 JST. Budget: PM-authorised $500 cap for this
work (on top of spend to date); hard stops below. Finals (dev3 ODD, OD ODD, proxy read #2) stay one-shot in H and are NOT run tonight
unless every pre-H gate passed and PM confirms.

## 0. What failed and why (facts)
1. Run 1 (g6e.2xlarge, distill3.py): budget stop at step 59 (pre-registered gate; ~6 s/step on 1 L40S).
2. Run 2 (g6e.12xlarge, distill3_ddp.py 4×L40S): OOM at step 42 (no-recompute threshold 1,536 tok too high).
3. Run 3 (same, threshold 1,024): stopped at step 133 by distill3's inherited guard "label mass < 0.5 for 5 consecutive steps" (exit 3).
   My monitor had a zsh word-splitting bug and missed it (fixed: §2.4).
4. Diagnosis: the guard's mass is full-vocab mass on the PRIMARY form token of each option only (distill3.py: prim = g[0]).
   Base model at step 1 already has 0.40 (median, train log), while eval label_mass (all forms, llama-server) is ~1.0 for base.
   HF and llama-server templates are identical after BOS (checked on instance: same text, same token head [2,105,2364]).
   => the guard (copied from distill2, where a CE/mass term pushed primary mass to ~1) is mis-calibrated for distill3's loss
   (KL over primary tokens only, no mass term — frozen). It fires on the base model's normal state, not on divergence.
   Confirmed (massdiag.py, base HF bf16 eval mode, 50 teacher items every 300th row, at the exact training slot):
   all-forms mass mean 1.000 (0/50 < 0.5); primary-only mass mean 0.864, 7/50 < 0.5 (model emits non-primary forms such as
   'c', 'b', 'No'; eval max-pools forms so these are correct answers). attention_dropout 0.0. 8-sample step means of a
   metric with 14% near-zero items fall below 0.5 routinely (observed DDP 16-step window means 0.36–0.79) => guard false positive.
   Note: train-log step means (~0.6) are lower than this 50-item mean (0.86); sample/family mix differs (not re-measured).

## 0b. Supersession (explicit, on PM authority 2026-12-04 ~02:00 JST: "$500 cap, do not stop training, speed up, make it succeed")
- This addendum SUPERSEDES PLAN_D rev2 §2 ($20 cap; one retrain) and PLAN_D rev2 §4 ("distill3 exit 3 = deterministic failure → STOP").
- Launch count: run 1 (budget stop), run 2 (OOM), run 3 (guard exit 3); this is launch 4. None of runs 1–3 produced a checkpoint and
  NO evaluation output of any d3 model has been seen, so restarts cannot select on results. All launches and logs are kept in aborted/.
- Everything in PLAN_D rev2 §5–§9 (convert, eval harness, stats, decision table, artefacts) stays in force.

## 1. D training — design to succeed
- [Superseded in part by §1b: lr and loss amended.] Data (15,643 → 15,014 used, 629 > 4,096 tok), targets, r16/α32/2 ep/accum 8/seed 0/T=1, schedule: UNCHANGED.
- Execution: distill3_ddp.py (4×L40S data-parallel; identical 8-sample steps; LoRA grads all-reduced SUM of KL/8; same init via seed;
  no-recompute only for ≤1,024 tok; expandable_segments). Disclosed deviation: sha differs from FROZEN distill3.py; batch-of-1 forward
  (no padding) instead of length-bucketed micro-batches — gradient identical up to bf16 numerics.
- Guard replaced (disclosed deviation; the guard is not part of PLAN_JEV v4 §3, it is a distill2 leftover):
  abort only on (a) NaN/inf KL, (b) 50-step rolling mean KL > 2× rolling mean of steps 1–50 after step 300, or
  (c) 50-step rolling primary mass < 0.05 (readout collapse). Logging of primary mass kept.
- Readout-coverage check (risk created by no mass term): in eval, count items where any option token is missing from the server's
  top-200 (student_probs floor fallback). >2% of items in any d3 arm → report as harness risk (does not change gate).
- Speed: expected ~2.2 s/step → 3,754 steps ≈ 2.3 h. Optional speedup NOT used (2-sample packed forward) to avoid new code risk.
- Pre-launch hygiene: rotate remote ~/lora-d3.log.jsonl and ~/distill3.log to ~/aborted3/; LoRA params broadcast from rank 0 after
  init; monitor.py has a 5-min start grace and stall detection during poll errors.
- OOM smoke (≈3 min, before the full run): a 2-step run on the longest ≤1,024-token sample (no recompute) and the longest
  4,096-token sample (recompute) per rank via env D3_SMOKE=1 is NOT implemented to avoid new code paths; instead the run-3 log reached
  peak 42.7 GB over 133 steps; if an OOM occurs, the threshold is lowered to 768 and the run relaunched (counted, disclosed).
- Retrain policy: this restart is the bug-retrain (guard bug). No further retrain except crash with no code change (resume impossible;
  fresh run). Final checkpoint only.

## 1b. D-amend after run 4 (real divergence) — rev 3
- Run 4 (launch 4, frozen loss/lr, new guard): healthy to step ~385 (25-step means: KL 0.37–0.55, acc 0.78–0.88, primary mass rising
  to 0.82–0.96), then abrupt collapse at step 388: primary mass 0.52 -> 0.0000, acc -> 0.25, KL 0.5 -> 1.5, sustained; guard
  "mass collapse" fired at step 434 (logs: aborted/run4.log*). This is divergence, not a guard artefact. Onset follows a long-sequence block (steps 377–384, 2,021–4,088 tok) at a length-sorted chunk boundary into a noul-heavy short chunk (385–387: noul 7/8, 8/8, 8/8; 62–158 tok; reconstructed order) at peak lr — noul block = trigger; collapse persisted after the length mix changed (425–434) => model-state collapse.
- Mechanism: the frozen loss (KL over primary option tokens, renormalised) has no term on the full-vocab option mass; nothing stops
  the readout slot from moving its mass to a non-option token, after which option logits are unconstrained and the renormalised
  distribution degrades. d2 (distill2) trained stably with lr 5e-5 and beta 0.1·(−log primary mass) (+CE).
- Amendment (on PM authority "make distillation/training succeed"; disclosed; no eval output of any d3 has been seen):
  (1) loss = KL(target || student) + 0.1·(−log primary-option mass)  [distill2 beta term, same definition];
  (2) lr 1e-4 -> 5e-5 (d2 value). Everything else unchanged (data, targets, r16/α32, 2 epochs, accum 8, cosine 3% warmup, seed 0,
  max_len 4096, clip 1.0, final checkpoint). Grad-norm logged. Resume-only adapter snapshots every 500 steps (never evaluated; only the final checkpoint is evaluated). Readout-coverage check (§1) reported for d3a. Extra guard: 10-step mean primary mass < 0.05 -> abort.
- Consequence: the D candidate is "d3a" (amended), not the frozen d3 config. D decision table, sets, harness, stats unchanged.
  Reported as a deviation from PLAN_JEV v4 §3 frozen hparams. If run 5 diverges too: STOP, report (no further amendment tonight).
- Time: ~2.1 s/step -> ~2.2 h -> post-D results ~06:00 JST; schedule shifts +~1 h, G0 decision moves to ~07:00.

## 2. Infrastructure
1. Instance A = <instance-id> as g6e.12xlarge (4×L40S, 48 vCPU): training, then d3 eval (GPU0–1), F latency (GPU2), cascade (GPU3).
2. No second instance (a copy of A's volume would need A stopped and delay training). d2-baseline arms and base-thinking
   records run on A after training, 4 GPUs in parallel (≈30 min).
3. Cost: g6e.12xlarge on-demand price verified via pricing API before restart (~$15/h assumed). Hard stop for tonight: $120.
4. Monitoring: python poller (not shell word-splitting) every 60 s: writes step/s/kl/mass/alive; exits non-zero on crash/abort/stall
   (>10 min without new step). On any non-zero exit: collect logs, stop instance, report.
5. Stop instance at every terminal state; verify 'stopped'.

## 3. Post-D levers toward #1 (each EVEN-only gated; v4 decision table governs D; nothing here touches ODD/proxy)
Board facts (PLAN_JEV §0): capability = mean(I, C); #1 31B 89.5; best 12B 78.4; our d2 proxy I 50.8 / C 78.0 (Noul hard tier −31.6,
Choice hard 58, Score hard 49). Constraints: adj p50 ≤ 1.233 s (raw p50 ≤ 0.54 s on our L40S formula), any item > 10 s adj = wrong,
cost ≤ $0.0646/1k, ≤ 2,870 prompt tok/decision (12B).
- L1 (accuracy, D): d3 1-token readout — the main lever; gated by D.
- L2 (accuracy, cascade): stage 1 = d3 1-token with calibrated conf; stage 2 = short native thinking (base, LoRA scale 0, as teacher)
  only when conf < τ. p50 stays at 1-token latency iff stage-2 share < 50% (target ≤ 35% for margin). Per-item latency must stay
  < 10 s adj → think budget B chosen so measured raw time(B) ≤ 4.0 s on L40S (2×4.0+0.15 = 8.15 s) — measured, not assumed.
  Stage-1 confidence uses T_d3 (crc32 half of OD EVEN), NOT the E per-type T (which is fit partly on dev3 EVEN). Latency bound per item = stage-1 time + thinking-prompt prefill + B decode, all measured; cost includes thinking output tokens (cascade_sim.py + cascade timing to be written and audited before use). Selection of (τ, B) on OD EVEN only; dev3 EVEN is the confirmation gate: cascade − d3 1-token on dev3 EVEN, paired bootstrap
  CI lb > 0, and p50/cost gates pass. Report I/C effects as proxy-free internal numbers only.
- L3 (calibration, E; reported as in-sample): per-type T (Choice/Noul/Score) fit on OD EVEN + dev3 EVEN by NLL, Noul band-miss non-increasing (v4 §4-E).
  Applied to both 1-token and cascade outputs.
- L4 (speed, F): tokens/decision (computed) and raw p50/p95 on L40S -np 1 for the 1-token path and cascade path; F gate per v4.
- L5 (strength, G 31B): only if D = PASS and F 31B token gate passes (v4). Quota: G bucket 64 vCPU allows g6e.2xlarge/16xlarge
  (1 L40S) as planned in v4 G0. Not started tonight unless D = PASS by 06:30 JST; G0 smoke only (≤ $45 stop), PM informed.
- Out of scope tonight: new teacher data, new templates, hparam changes, any proxy read, ODD reads.

## 4. Schedule (JST; UTC = JST − 9)
| Time | Work | Exit / gate |
|---|---|---|
| 02:45–03:20 | massdiag result; this plan → adversarial audit loop to PASS | audit PASS |
| 03:20–03:30 | price check; restart training (distill3_ddp + new guard) on A; python monitor | first 50 steps OK, s/step logged |
| 03:30–05:50 | training (~2.3 h). Meanwhile local: write cascade_sim.py (offline τ,B search), e_calib.py, f_latency.py, stats_d.py, H runbook; dry-run scripts on existing d2 records | SAVED, final log |
| 05:50–06:00 | convert lora-d3 → f16 GGUF; sha | file + sha |
| 06:00–06:30 | GPU0 d2 arms, GPU1 d3 arms (student_probs, OD EVEN + dev3 EVEN); GPU2 base-thinking records with per-budget cuts on OD EVEN + dev3 EVEN (stage-2 cache); GPU3 F latency (1-token + thinking tokens/s) | errors ≤0.5%, harness check ≥99% |
| 06:30–06:45 | T_d3 (calibrate.py, crc32 half), stats_d.py → D decision.json | D verdict |
| 06:45–07:15 | E per-type T; cascade_sim on OD EVEN (select τ,B) then dev3 EVEN confirm; F gates | E/F/L2 JSON |
| 07:15–07:30 | collect artefacts, manifest, stop A (unless G0 approved) | stopped |
| 07:30–09:30 | if D = PASS: G0 smoke per v4 (31B on g6e, ≤ $45) after PM ping; else: H runbook + disclosure draft, no ODD read | G0 report / runbook |
| 09:30–10:00 | final report (verdicts, numbers, $, risks, next decisions for PM) | report |
Slack: if training slips, everything after shifts; nothing is skipped silently. If D = STOP: E/F still measured (reference), L2/G not pursued.

## 5. Stop rules (any → stop instance, report)
crash/abort without code fix; spend projection > $120 tonight; harness check < 99%; error rate > 0.5% in an arm; any ODD/proxy read
requested by a script; audit FAIL on an unplanned change.

## 6. Artefacts (train/runs/jev/d-20261204/)
teacher_all.jsonl, distill3_ddp.py (+sha, diff vs distill3.py), distill3.log, lora-d3.log.jsonl, targets.json, lora-d3-f16.gguf,
T_d3.json, d2_/d3_ eval JSONLs, harness_check.json, bootstrap.json, decision.json, E_calibration.json, F_serving.json,
cascade_select_odeven.json, cascade_confirm_dev3even.json, aborted/ (runs 1–3 logs), manifest.json (all sha256, config, timings, $).

## 1c. Run-6 fix after run 5 (D-amend kept) — rev 4 (PM approved option A, 2026-12-04 09:20 JST)
- Run 5 (D-amend, lr 5e-5 + beta 0.1): healthy to ~930 (mass ~0.997, acc ~0.85) but per-step gnorm spikes from step 301
  (window maxima 20k/71k/115k); collapsed 948–958 (11 consecutive all->1,024-tok steps), guard fired at 958. Logs aborted/run5*.
- Diagnosis (no training; resume-500 snapshot, gd/*.jsonl, gm.jsonl): per-sample grad norm is dropout-mask dependent
  (same sample, seeds 0..3: 72 / 812 / 37,267 / 823); spikes concentrate in LoRA-B of layer-11 self_attn.k_proj, layer-11 o_proj,
  layers 0/2 o_proj; grad-ckpt on/off/toggle identical (ckpt toggle ruled out); eager attention worse (ruled out). Long sequences
  spike more often (9.2% of all-long steps >1000 vs 0.4% short) => collapse when long steps cluster.
- Fix: distill3_ddp6.py = distill3_ddp.py + per-sample gradient clipping: each sample's full LoRA grad is clipped to L2 norm 1.0
  (same constant as the existing global clip; no new tuned constant) before the 1/8 accumulation; global clip 1.0 kept.
  Rationale: AdamW is ~invariant to grad scale, so per-sample clipping mainly stops one outlier sample from setting the step
  direction. Disclosed consequence: with per-sample norms mostly >1 (median 5–15) almost every sample is clipped, i.e. samples are
  near-equally weighted in direction (high-KL samples lose relative weight). Logged: ps_gnorm_max, ps_clipped per step.
- Unchanged: data, targets, loss (KL + 0.1·(−log primary mass)), lr 5e-5, r16/α32, lora_dropout 0.05, 2 epochs, accum 8, cosine 3%
  warmup, seed 0, guards, resume-only snapshots, final checkpoint only, eval/stats/E/F/cascade scripts. Fresh run from scratch.
- Retrain policy: launch 6 is the last D launch. If run 6 diverges (guard abort): STOP and report; no further amendment.
- Schedule: audit → launch ~10:00 JST → SAVED ~12:20 → post_d (eval, think records, F) ~13:00 → stats/E/cascade ~13:15.

## 1d. Run 7 after run-6 divergence — rev 5 (PM approved option 1, 2026-12-04 ~10:10 JST)
- Run 6 (per-sample clip): collapsed at 557–629 (mass 0.999 -> 0.002, guard 629). Per-sample clip bounded the step gradient
  (gnorm <= 1) yet collapse happened earlier => outlier-direction hypothesis rejected; AdamW per-element normalisation keeps step
  size regardless of clipping. Interpretation: the LoRA matrices where spikes concentrate (layer-11 k_proj/o_proj, layers 0/2 o_proj)
  drive an instability. Logs aborted/run6/.
- Fix (PM-approved architecture change, disclosed): distill3_ddp7.py = distill3_ddp6.py with those 4 language-model modules removed
  from LoRA target_modules (regex negative lookahead; runtime assert: exactly 4 excluded, none carries lora_*). Per-sample clip kept.
  All else unchanged (data, targets, loss, lr 5e-5, r16/α32, dropout 0.05, 2 ep, accum 8, schedule, seed 0, guards, final ckpt only).
- Launch 7 is the last D launch; divergence => STOP, report. Eval chain post_d.sh (think records produced separately) unchanged.

## 1e. Strict "1-token = thinking" criterion (PM request 2026-12-04 ~11:50 JST; pre-registered BEFORE any d3 output exists)
- Question: does d3's 1-token readout answer correctly the items base thinking answers correctly?
- Thinking reference: think_{od_even,dev3_even}.jsonl (base model, budget 768, field "correct"; produced 10:00–10:50 on separate
  g6e.2xlarge, cascade.py --tau 2 --no-lora, same gguf sha 93567e57…). d3 1-token: argmax of d3_{ds}.jsonl logits == gold.
- Baseline already known (d2, OD EVEN, n=1,175): thinking 91.15%, d2 1-token 79.06%, P(d2 correct | thinking correct) = 84.31%.
  dev3 EVEN thinking 87.09%.
- STRICT PASS iff on BOTH OD EVEN and dev3 EVEN:
  (a) acc(d3 1-token) − acc(thinking): template-stratified paired bootstrap (10k, seed 0) 95% CI lower bound ≥ −1.0 pp, AND
  (b) coverage = P(d3 1-token correct | thinking correct) ≥ 95.0% (point estimate; CI reported).
  Otherwise STRICT FAIL; report both numbers, coverage CI, and the count of items thinking-correct / d3-wrong per template.
- Not a gate of PLAN_JEV v4; reported alongside the D verdict. No threshold changes after d3 outputs exist.
