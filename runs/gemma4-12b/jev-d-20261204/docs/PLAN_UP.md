# PLAN_UP — upstream redesign after D STOP (rev 2, 2026-12-04 12:55 JST; rev 1 FAILED audit, fixes listed in §7)

Scope: diagnose why d3 (1-token) gained only +1.5 / +5.1 pp and design next steps reusing the methods that built the P* cascade
(d2 = distill2). Numbers are EVEN sets only (OD EVEN n=1,175, dev3 EVEN n=604). dev3 ODD / OD ODD / public JevBench are NOT
touched (finals stay one-shot in H).

**Status of dev3 EVEN:** during this session dev3 EVEN was inspected per template (E5–E7, strict result). Any idea derived from
those inspections (e.g. injection arbitration) is EXPLORATORY on dev3 EVEN and cannot be confirmed on it.

## 0. Evidence (verified by audit against files in this directory)

| # | Fact | Source |
|---|---|---|
| E1 | D verdict STOP: d3−d2 = +1.53 pp [−0.26, +3.32] OD EVEN; +5.13 pp [+2.32, +8.11] dev3 EVEN | decision.json, bootstrap.json |
| E2 | Strict "1-token = thinking" FAIL: d3 80.68 vs think 91.15 (OD), 78.97 vs 87.09 (dev3); coverage 85.5 / 82.3 % | strict_result.json |
| E3 | Eval templates disjoint from the 80-template pool (0/11 OD, 0/17 dev3); OD families absent from training | teacher_all vs *_eval |
| E4 | Train acc late run 7 ≈ 0.88–0.90 vs eval 0.79–0.81 → template-transfer gap | r7.jsonl |
| E5 | 1-token computation ceiling (think − d3): +46.5 num.discount_tax, +35.7 conflict.budget_alloc, +32.2 jaggedness, +28.3 prob.expected_wait, +24.0 fairness, +21.1 cls.extract_amount, +17.8 date.late_bucket | per-template |
| E6 | Thinking fails on injection (dev3 only; OD has no inj.*): inj.bizdeadline 45.9 vs d3 89.2; inj.priority 18.2 vs 86.4 | per-template |
| E7 | Oracle(d3 ∪ think) 93.87 / 94.37 vs think 91.15 / 87.09 | records |
| E8 | Think budget 768: 36 % (OD) / 44 % (dev3) truncated; truncated acc 78 % vs 98.5 / 93.8 % (confounded). Think wall time ≥5 s per item; cut readouts exist only for B ∈ {64,…,512} | think_*.jsonl |
| E9 | T_d3 = 1.904; with calibrated conf, τ ∈ [0.80, 0.99] sends ≥44.7 % (OD) / ≥71.4 % (dev3) to stage 2 | T_d3.json |
| E10 | d3 targets: argmax = gold on 15,643/15,643; no full-vocab CE anchor → collapse in runs 4–6 | jev_targets, d_report.md |
| E11 | distill2 (d2) recipe — full parameter table in §3 P2 | distill2.py, train_d2.sh |
| E12 | Rationales available: train_cot.jsonl 4,830 rows (qwen_think 4,790; ext_cot 703; 4,622 ids also in teacher_all); teacher_all `cots` field on 1,620 rows (61 templates, gpt-6-luna step-by-step) | files |
| E13 | 1-token latency (d2, L40S, -np 1): prefill p50 98.8 ms, end-to-end p50 176 ms | lat_d2.json |
| E14 | Latency/cost constraints (PLAN_V5 L2): stage-2 share ≤ 0.35, p50 adj ≤ 1.233 s, worst raw ≤ 4.0 s, token proxy ≤ 0.8×2870 | cascade_sim.py |

## 1. Weaknesses
- W1 Computation ceiling (E5) — structurally a thinking task; under E14 only short thinking (B ≲ 100–150 tokens) is deployable.
- W2 Thinking overturns correct 1-token answers on injection (E6) — exploratory, dev3-derived.
- W3 Template transfer (E3/E4).
- W4 Over-confident raw logits / weak routing signal (E9) — a cascade under the 0.35 share cap is likely infeasible with d3.
- W5 Objective fragility (E10).
Consequence: under E14 the scored system is essentially the 1-token model plus at most a short-thinking rescue for ≤35 % of
items. The main lever is therefore the 1-token model itself (P2, P3); cascade work (P1) is bounded.

## 2. Upstream review
| Layer | d3 | Problem | Proposed (d4) |
|---|---|---|---|
| Objective | KL(soft) + 0.1 mass | no anchor (W5) | distill2: 0.7·KL + 0.3·CE_fullvocab(gold) + 0.1·mass |
| Reasoning signal | none | W1/W3 | distill2 AUX rationale CE in the native thought channel |
| Sampler | length buckets | coherent drift (T4) | full shuffle (deviation from distill2, flagged) |
| Data | 80 templates | W3 | P3 (separate plan) |

## 3. Plan

### P1 — Deployable cascade check with d3 (no training; ~$0 extra; runs when F_serving.json exists)
- Run the pre-registered cascade_sim.py (PLAN_V5 L2) unchanged: selection on OD EVEN, confirmation on dev3 EVEN, τ ∈ [0.80, 0.99],
  B ∈ {64..512}, constraints E14. dev3 EVEN was inspected, but the τ/B cascade was pre-registered before that and is not derived
  from it; this is disclosed in the report.
- Expected (E9): NO_FEASIBLE_CONFIG. Even if feasible, the report notes dev3 EVEN was inspected this session. Stop rule: NO_FEASIBLE_CONFIG → P1 STOP (no τ-range extension, no re-run).
- P1x (exploratory, NO gate): injection arbitration — fixed rule registered now, not tuned: "if stage 2 disagrees with stage 1 and
  stage-1 calibrated conf ≥ 0.80, keep stage 1", applied to all templates at τ = 0.99, B = 512 (fixed now; reported with latency columns). Reported on OD EVEN and dev3 EVEN as exploratory only.
  Confirmation only in H finals (one-shot) or on newly generated, decontaminated inj.* instances (P3).
- Dropped from rev 1: budget-1536 records (P1b) — infeasible under worst raw ≤ 4.0 s; not run.

### P2 — d4 = distill2 recipe on the expanded pool (training; ≤ $45; REQUIRES PM APPROVAL for every row marked ★)
Parameter table (distill2.py / train_d2.sh → d4):

| Parameter | distill2 (d2) | d4 | Note |
|---|---|---|---|
| Data | train_cot 4,830 (61 tpl) | teacher_all 15,014 (629 > 4,096 tok removed, PLAN_V5 §1) | ★ larger pool |
| Soft target | λ·onehot(gold) + (1−λ)·t0, λ 0.7 (distill2.py:64) | identical formula with teacher_all `t0` (jev_targets / t_think NOT used) | ★ differs from d3 |
| Loss | α 0.7 KL (T=1) + 0.3 CE_fullvocab(gold) + β 0.1 mass | identical | ★ vs d3 |
| AUX | γ 0.5, 2 aux/step, stage1_frac 0.25 (ext_cot first, then qwen_think), max_rat 2,048 | identical; pools: stage 1 = ext_cot 703 + teacher_all `cots` 1,620; stage 2 = qwen_think 4,790 | ★ cots added |
| lr / schedule | 5e-5, cosine, 3 % warmup | identical | |
| Epochs | 1 | 1 | ★ PLAN_V5 used 2 |
| Accum | 8 samples/step | 8 samples/step global (2 per rank × 4 ranks) | same effective batch |
| Aux per step | 2 (single GPU) | 2 global: ranks 0 and 1 each run one aux sequence per step | same count |
| Clip | global grad-norm 1.0 | global 1.0 only (per-sample clip removed for fidelity) | ★ |
| LoRA | r16, α32, dropout 0.05, all q/k/v/o/gate/up/down | identical (full targets); fallback launch = run-7 exclusion | ★ |
| Sampler | length-bucketed micro-batches (padded) | batch-1, full shuffle (no buckets) | ★ deviation (T4) |
| Max len | 8,192 | 4,096 main; aux ≤ 4,096 incl. rationale | ★ memory (run 2 OOM) |

- Port details (implementation audit): `cots` items use key `cot` (map to rationale text like ext_cot `text`); aux loss γ·la/2 on ranks 0 and 1, SUM all-reduce (= distill2 scaling).
- Memory: aux sequences up to ~4k tokens run with gradient checkpointing on (as run 7 long samples, peak 42.9 GB); smoke test of the
  longest aux on one rank before launch.
- Launches: at most 2 (second only on guard abort, restoring BOTH run-6 per-sample clip and run-7 exclusion). Final checkpoint only.
- Gate: D table vs d2 (PASS ≥ +6 both; PASS-12B-only ≥ +3 both; else STOP). Secondary: vs d3, strict §1e, T_d4.
- Honest prior: STOP is the most likely outcome (expected d4 − d2 ≈ +1.5 to +5.5 on OD; gate needs lb ≥ +3 on both).

### P3 — Data for unseen families (separate plan + audit; not executed now)
New code-gold template families for OD skill axes and new inj.* instances, decontaminated vs OD/dev3 (both parities) with the
existing pipeline; teacher = base thinking. Also serves as the clean confirmation set for P1x.

## 4. Expected effect
- P1: likely NO_FEASIBLE_CONFIG → the cascade cannot be the scored system under E14 with d3.
- P1x: exploratory number only.
- P2: +0 to +4 pp over d3 on 1-token; main value = stable training and calibration; gate PASS unlikely.
- P3: only lever aimed at W3 (largest structural gap on OD).

## 5. Stop rules / budget
- PLAN_UP cap $50 (P2 ≤ $45, P1 ≈ $0 beyond the running F); program cap $500. P2 only after PM approval of ★ rows.
- P1 NO_FEASIBLE_CONFIG → P1 STOP. P2 two guard aborts → STOP. No ODD/public reads. Instances stopped and verified after each phase.

## 6. Order
P1 + P1x (local, after F) → report → PM decision on P2 ★ rows → P2 implementation + audit → training (~2.5 h) → eval.

## 7. Changes from rev 1 (rev 2 audit: PASS; non-blocking notes applied in rev 2.1) (audit findings)
1. P1a arbitration → P1x exploratory, fixed rule, no dev3 confirmation. 2. Pre-registered cascade_sim unchanged + NO_FEASIBLE stop
rule; F_serving.json prerequisite. 3. P1b (1536) dropped (latency-infeasible). 4. Gate now the pre-registered cascade_sim gate
(cascade vs d3 1-token), not A3−A1. 5. P2 parameter table with ★ approval items. 6. E12 corrected (cots 1,620 rows; 4,622 overlap).

## 8. rev 3.1 — PM direction (13:05 JST): 1-token via better ZERO-SHOT inference; more training data APPROVED
(rev 3 FAILED audit; fixes in §8.4. rev 3.1 audit: PASS)

### 8.1 Evidence from the P* (cascade-side) history (EVEN ids only; *_odd* files not opened)
| # | Fact | Source |
|---|---|---|
| H1 | OD EVEN 1-token, errors counted wrong: base 78.21 %, d2 79.15 %, d3 80.68 % (d3 − base +2.47; d3 − d2 +1.53 [−0.26, +3.32], n.s.) | phase1b/od_base_aws.jsonl (EVEN-filtered), d2_od_even.jsonl, d3_od_even.jsonl, bootstrap.json |
| H2 | P* gain came from stage 2 (base thinking). OD EVEN, in-sample best of 12 configs: 95.74 % at τ 0.95 / budget 1536 (75.7 % thought); budget 512 → 87.7, 1024 → 94.1. dev2 EVEN: cascade 93.38 = all-think 93.38 (+26.2 vs base) | phase3/w1_w2.txt, FROZEN.txt |
| H3 | d2's stage-1 role = calibrated gate (T 0.96) | FROZEN.txt, T.json |
| H4 | d2 training: readout mass 0.47 at step 1, dipped to 0.23 (step 2), 0.39–0.89 through step 14, ≥ 0.99 from ~step 15 onward and never collapsed in 604 steps; aux CE 1.15 → 0.38 (last-50 mean 0.46). The early dip is tolerated because the guard ignores steps ≤ 30 | phase1b/lora-d2.log.jsonl |
| H5 | HYPOTHESIS only: data diversity (d3: 15k items / 80 templates) mattered more than the aux rationale (d2) for unseen templates. Supported only on dev3 EVEN (+5.13 [+2.32, +8.11]); OD difference not significant; recipes differ (confounded) | H1, bootstrap.json |

### 8.2 Reuse decisions
- R1 Teacher for NEW data = P* stage 2 (base thinking, budget 1536, same gguf / cascade.py / prompt.py).
  Target for new items: λ·onehot(gold) + (1−λ)·t1536, λ = 0.7, where t1536 = option probabilities read out after thinking at 1536
  if the run was NOT truncated; if truncated at 1536 → t0 (as distill2). Existing 15,014 pool keeps the P2 target (λ-mix with t0).
  → P2 ★ "Soft target" row is amended accordingly (approval pending).
  Rationale (thought text) is saved and used as aux ONLY if the thinking prediction equals the code-computed gold and the run was not
  truncated (guards against E6-type wrong reasoning).
- R2 Objective = d2 anchor (0.7 KL + 0.3 CE + 0.1 mass); guard keeps distill2's step ≤ 30 exemption plus the run-5..7 collapse guards.
- R3 Rationale aux kept (γ 0.5, 2/step), secondary.
- R4 Diversity = main lever (P3 promoted). New data must stay disjoint from all evaluation material (§8.3).
- Not reused: cascade as the scored system and budget-1536 inference (latency E14).

### 8.3 P3 data — size, cost, stop rules, decontam, and what "zero-shot" means here
- Family specs are written from the PLAN_JEV skill-axis DESCRIPTIONS only (no OD/dev3 item text is read to design them; the per-template
  failure tables E5/E6 are NOT used to choose families). At least 14 new families (12 trained + ≥ 2 HELD OUT) (generated, decontaminated,
  never trained on) as a clean zero-shot check (n ≥ 300 each).
- Size: N_train = 4,500 new items (375 per trained family) + held-out 600 (see cost line).
- Teacher cost (corrected): records give sum(sec)/16/n = 3.73 s/item (OD EVEN) and 4.71 s/item (dev3 EVEN) per L40S at budget 768
  with 16 slots; budget 1536 ~ 2x -> 7.5-9.5 s/item/GPU. N_train reduced to 4,500 (12 families x 375) + held-out 600 = 5,100 items
  ~ 10.6-13.5 GPU-h ~ $28-35 at ~$2.6/GPU-h (g6e.12xlarge) + setup. CAP $45. Projection checkpoint after the first 200 items:
  if projected total > $45 -> stop, stop instances, report (no N change without PM).
- Truncation rule: if > 40 % of a family's items truncate at 1536, that family is kept with t0 targets only (no aux) and flagged.
- Decontamination (blinded): a script compares new items against OD (EVEN+ODD), dev3 (EVEN+ODD), dev2, and public JevBench
  (template id overlap, exact/normalized-state hash, 8-gram overlap of question+state text) and outputs ONLY flag counts and flagged
  NEW-item ids; no human/agent reads ODD or public content. Any flagged new item is dropped. Gate: 0 flags after dropping.
  ONE generation pass only: flag results are never used to redesign or regenerate families (no tuning loop against ODD/public).
  The decontam script is written and audited without opening ODD/public files. Requires explicit PM approval that a counts-only
  script may read ODD/public files for decontamination (standing rule: "never use"); until approved, decontam runs against EVEN
  sets + dev2 only and P3 data is NOT used for training.
- Claims: OD EVEN and dev3 EVEN results are reported as "unseen-template (family-informed for OD via skill axes)", NOT zero-shot.
  Zero-shot is claimed only on the held-out new families and, one-shot, in the H finals.
- Budget: PLAN_UP cap raised from $50 to $95 (P2 ≤ $45 + P3 teacher ≤ $45 + P1 ≈ $0); program cap $500 unchanged. Needs PM OK.

### 8.4 Fixes vs rev 3 audit
1 H4 corrected + guard exemption stated. 2 H5 → hypothesis. 3 zero-shot claim restricted; families from axis descriptions; ≥2 held-out
families. 4 R1 target vs P2 table reconciled (t1536 for new items, t0 for existing pool). 5 N (4,500 + 600), corrected cost basis, cap, truncation and rationale gates
added. 6 Blinded decontam incl. public JevBench, counts-only output. Non-blocking: H1 errors-as-wrong, single d2 source, H2 labelled
in-sample.

## 9. PM approval (2026-12-04 ~13:10 JST): ALL granted
- PLAN_UP cap $95 (P2 ≤ $45, P3 teacher ≤ $45); counts-only decontam script may read ODD + public JevBench (blinded, one pass);
  all P2 ★ rows approved (pool, λ-mix target with t0 / t1536, CE, cots aux, 1 epoch, global clip only, full LoRA targets, full shuffle,
  max_len 4,096).
- Correction (13:15 JST): the existing pool teacher (teacher_think.py) ALREADY used budget 1536 (teacher_all: 1,317/15,643 = 8.4 %
  truncated, max think_tokens 1536). So "t1536" = the pool's t_think; the 768 figure applies only to the eval-side think records.
  P3 teacher = teacher_think_p3.py (identical + saves think_text). P2 target for the existing pool stays as approved (λ-mix with t0).

## 10. Speed-up (PM 13:35 JST: "finish faster, parallelise") — rev 3.2
- Teacher cost basis corrected with the pool's own measurement: teacher_all mean sec 116.5 at np 40 → 2.91 s/item/GPU at budget 1536
  (the 3.73–4.71 figure was from eval-side think records at np 16). 5,100 items on 7 × g6e.2xlarge (56 vCPU ≤ 64, np 40 each, runp3.sh
  = Phase-C runc.sh with teacher_think_p3.py) ≈ 35 min, ≈ $10. Projection checkpoint kept (≈200 items per the whole fleet).
- Overlap: d4 code audit runs while the teacher runs; d4 smoke (--smoke) on the 12xlarge immediately after the 2xlarge fleet stops.
- d4 eval: d3/d2 arms not re-run (d2 records exist; d4 vs d2 paired on the same ids); F not re-run (same architecture; F_serving.json
  of d3 reused for latency) → eval ≈ 15 min on 2 GPUs.
- New ETA: data+audit ~14:30 → teacher ~15:10 → d4 train (~1.8 h) ~17:00 → eval ~17:20.

## 11. Speed (PM 15:20 JST: "faster; kernel optimisation if needed")
- Measured d4 run 1: 4.4 s/step (2,369 steps ≈ 2.9 h). Cause: ranks 0/1 also run the aux sequence; ranks 2/3 idle at the barrier.
- Change: deterministic LPT load balancing of each step's 8 main + 2 aux jobs over 4 ranks (cost ≈ tokens ×1.33 if recompute,
  ×1.6 for aux). Same samples, same per-job loss scaling → same summed gradient (bf16 summation order aside). Restart from scratch
  (no checkpoint mixing); the partial run (≈ first 100 steps) is discarded and logged in aborted_d4/ as "speed restart", not a guard abort
  (does not consume the fallback launch).
- Kernel options considered and NOT used now: flash-attn 2 / Liger fused CE (not installed for torch 2.14+cu130; build time and
  correctness risk exceed the gain); torch.compile (PEFT + toggled checkpointing).

## 12. d4 evaluation plan (pre-registered 16:40 JST, before any d4 output exists)
1. On instance (eval_d4.sh, auto after SAVED): d4 1-token on OD EVEN + dev3 EVEN; held-out P3 families (p3_heldout_eval.jsonl, 600 items,
   p3.route.constrained_cheapest + p3.contract.clause_exception, never trained) for d4, d2, d3 and base (scale 0). Then self-stop.
2. Local, in this order: T_d4 = calibrate.py on d4_od_even (crc32 cal half, NLL) → stats as stats_d.py with d4 in place of d3 (D decision
   table vs d2 records already on disk; harness check reuses the d2 in-session records) → strict criterion §1e for d4 → zero-shot.
3. ZERO-SHOT criterion (the only zero-shot claim): on the 600 held-out items, acc(d4) − acc(base) template-stratified paired bootstrap 10k
   seed 0: ZS-PASS iff CI lb > 0; also reported d4 − d2 and d4 − d3. Not a PLAN_JEV v4 gate.
4. If D = PASS or PASS-12B-only → E (e_calib.py on d4). F: tokens/latency unchanged (same architecture, same prompt) → d3 F_serving.json
   reused, disclosed. G: blocked regardless (31B token gate: mean 1,016 tokens > 0.8 × 1,080). H (ODD finals, proxy read #2) only on PM order.
