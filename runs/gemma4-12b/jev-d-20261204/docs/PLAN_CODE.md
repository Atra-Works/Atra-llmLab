# PLAN_CODE — program-aided decisions: accuracy first, then ≤ ~1,000 ms (rev 3, 2026-12-04 17:40 JST; rev 1/2 FAILED audit — fixes in §6)

PM direction: performance first; speed next with ~1,000 ms per decision as the target; build code-generation ability AND a design that
makes the model keep to it; use frontier research. Inputs: LITREVIEW.md, LITREVIEW_CODE.md, runs/expr5 (past expression method),
codegen_probe/ (C0 measurement, running), d4 (training, result ~19:05).

## 0. Facts this plan rests on
| # | Fact | Source |
|---|---|---|
| F1 | 1-token vs thinking gap concentrates in computation templates (+18…+47 pp); none on lookup; thinking worse on injection | per-template tables, d3 |
| F2 | expr5 (single GBNF expression + literal grounding, no plan, no training): synthetic val 58.4→74.5 %; public-hard 72.5→75.7 % with only 25 % use and 129/222 error/guard-reject | runs/expr5/MONITOR_REPORT.md |
| F3 | Literature: code beats CoT on execution (arithmetic, aggregation, dates, thresholds), not on planning/grounding; strict format without room to plan hurts (CRANE, In-Writing); largest 7–14B gains = SFT on executed/verified programs then execution-reward RL (ToRL, SimpleTIR, ReTool, Table-R1); routing by probe/first token (SMART, When2Call) | LITREVIEW_CODE.md ([V] items only are relied on) |
| F4 | Serving: L40S Q4_0 llama-server, decode ~82 tok/s, 1-token decision p50 177 ms / max 593 ms; llama-server supports GBNF and n-gram speculation | F_serving.json, LITREVIEW_CODE.md |

## 1. Design (what is built)
- **Stage 1** — 1-token readout of the best available decision LoRA (d4 if D-PASS-class, else d3; fixed before C-phase eval).
- **Router** — program path taken iff stage-1 calibrated confidence < τ_p AND the item contains ≥ 2 numeric/date/time tokens (cheap regex,
  no item-specific rules). τ_p ∈ {0.6, 0.7, 0.8, 0.9, 0.95}; ADMISSIBLE only if it satisfies the latency rules below on OD EVEN;
  selected on OD EVEN among admissible values (highest accuracy; ties → lower routed share).
- **Latency rules (board rules, replacing PLAN_V5 E14 which was a stricter self-imposed limit; PM 2026-12-04: accuracy first, ~1 s target)**:
  R1 routed share < 0.45 (keeps the median on the 1-token path → p50 adj = 2×raw+0.15 ≤ 1.233 s, i.e. raw p50 ≤ 0.54 s, verified by
  measurement); R2 every raw decision on L40S ≤ 4.0 s. Sources conflict on whether the board's 10-s rule applies to measured or adjusted time
  (PLAN_JEV_RESEARCH.md:21/51 "measured"; PLAN_V5_OVERNIGHT.md:75 "adj"); 4.0 s raw ⇒ ≤ 8.15 s adjusted satisfies both readings with margin
  (= PLAN_V5 E14's worst-case rule, kept). Router length rule: the program path is skipped when prompt tokens > N_len, N_len = the largest
  length whose measured routed-path raw time (two prefills, no cross-LoRA KV reuse, + 140-token decode) ≤ 4.0 s, measured in C0b on L40S
  before C3 and fixed then. Hard n_predict cap 140 tokens on the program (≤ 150 chars PLAN + ≤ 100 tokens code); R3 mean tokens/decision ≤ 0.8 × 2,870 (cost cap). TARGET (reported, not gating in this plan): raw max ≤ 1,000 ms;
  expected routed-item latency ≈ 0.18 + pg1 prefill 0.1–0.5 + decode ≤ 140/82 ≈ 1.7 + re-readout prefill 0.1–0.5 ≈ 2–3 s on L40S
  (no KV reuse across LoRAs) → the 1,000 ms target is a C5 goal (speculation, merged request, shorter programs), not met by C1–C3.
- **Program path (format P)** — same chat prompt + fixed instruction suffix; model output under a GBNF grammar with two parts:
  `PLAN: <≤ 25 free tokens>\n` then 1–6 lines of restricted Python assignments `name = expr`, ending with `FACTS: name, name`.
  Expressions: + − × ÷ // % ** round abs min max sum len sorted, comparisons, and/or/not, if-else expressions, list literals, and
  helpers days_between(d1,d2), add_days(d,n), date(y,m,d), pct(a,b), minutes("HH:MM"), hhmm(m) (time of day; reuse calc.py hours/dtm). No imports/attributes/loops/IO.
  The plan part is free text (room to plan, F3); only the code part is grammar-constrained.
- **Execution** — in-process AST-whitelisted evaluator (extends calc.py/safe_eval), 50 ms timeout, Decimal for money.
- **Adherence / guards** (all must pass, else fall back to stage-1 answer):
  G1 grammar (guaranteed by GBNF); G2 execution without error; G3 grounding: every numeric literal must occur in the NORMALISED item
  text (full-width→ASCII digits, kanji numerals 一…十/百/千/万 converted, thousands separators removed, month names → 1–12, HH:MM split)
  as n, n/100 or 1±n/100 (expr v3 rule), or be a unit constant {0,0.5,1,2,7,12,24,30,31,52,60,100,365,1000,1440,3600}; numbers that only
  occur inside identifier tokens (e.g. option/rule ids like R53, item codes) are removed from the literal pool; G4 type/range sanity (finite, |x| < 1e12); G5 no boolean facts and no fact whose name or value equals an option label/id (the program
  must not encode the decision).
- **Decision after facts** — facts appended to the state as `[Computed facts] name = value` and the same 1-token readout re-run
  (a full prefill: no KV reuse across LoRAs). The program never outputs the decision itself (keeps calibration; option-format agnostic). (Alt. "program
  decides" is measured in C0 only.)

## 2. Phases and gates
### C0 — baseline code-generation ability (Mac MLX bf16, base model, NO eval items) — must COMPLETE before C1
The first probe run is invalid (8 items; conditions B/C empty; flat 160-token counts → bug). Fixed probe on a fixed "capability slice"
(CAP-200: 200 training-pool items, stratified over computation families of P3 + Phase-B, seed 0, kept OUT of C1/C2 training data).
Metrics (also used after C2 for pg1, same slice, same harness → before/after capability measurement):
  exec success, grounding pass (G3), G5 pass, FACT CORRECTNESS vs generator meta (P3/B meta fields) where available,
  format compliance WITHOUT grammar (does the model follow format P unconstrained), tokens, and answer accuracy with facts re-readout.
Use: choose facts-only vs program-decides; set the C1 sample count. Not a gate.
### C1 — program SFT data (AWS, ≤ $25)
- Pool: teacher_all (15,643) + P3 train (4,124) + Phase-B items — training pool only; never eval items.
- Generation: base Gemma (Q4_0, llama-server, GBNF of format P: PLAN as `[^\\n]{0,150}` chars then code lines; n_predict 140), 8
  samples/item at temperature 0.7, np ≥ 32 slots per GPU on ≥ 4 GPUs; n-gram speculation only if compatible with GBNF + per-request LoRA
  (tested on 50 items first).
- Acceptance (execution-verified, STaR/RFT style, all required):
  A1 G1–G5 pass; A2 where generator meta exists (P3, Phase-B), every FACT value that names a meta quantity matches it (tolerance 1e-6
  relative); A3 SERVING readout model (decision LoRA fixed in §1) with facts appended gives gold with margin p(gold) − max other ≥ 0.2,
  AND without facts the same model is wrong or has p(gold) < τ_max (= the largest admissible τ_p candidate) — i.e. the facts did work;
  A4 placebo control: the same facts appended to a DIFFERENT random item of the same family must not raise that item's p(gold) by > 0.2
  in more than 10 % of a 500-item audit sample (else the acceptance rule is declared leaky and C1 stops).
- Program/none mix: "none" targets are built from ROUTED-range items (conf < τ_max, ≥ 2 numeric tokens) where no sample passes A1–A3 but
  the no-facts readout is correct; mix fixed at ≤ 30 % none. At serving, "PLAN: none" → stage-1 answer (counted as "declined").
- Report acceptance separately for items WITH generator meta (P3, Phase-B: A2 applies) and WITHOUT (teacher_all: leakage control
  rests on A3, A4, G5), per family AND per base-difficulty bin (no-facts p(gold) quintiles) to expose selection bias toward easy items.
- Stop rule: fewer than 1,000 accepted programs in total → stop C1, report.
- Report acceptance per family; families with < 10 % acceptance are listed (no generator edits after seeing results: one pass).
- Cost: ~20k items × 8 × ≤140 tokens ≈ 19M decode tokens + ~160k re-readouts; throughput measured on the first 500 items; stop if the
  projection > $25 (then reduce items, not samples, with PM OK).

### C2 — program LoRA SFT (AWS 4×L40S, ≤ $20)
- New LoRA "pg1" on base (r 32, α 64, lr 1e-4, 1 epoch, CE on PLAN+code tokens only, max_len 4096; distill4_ddp infrastructure
  without the readout loss). The decision LoRA is unchanged; serving uses per-request LoRA selection (stage-1: decision LoRA;
  program: pg1; re-readout: decision LoRA).
- Single run + one retry on crash/divergence only; final checkpoint only.

### C3 — evaluation (EVEN only; pre-registered here)
- Arms (same harness): S = stage-1 alone; C = full design with τ_p selected on OD EVEN (admissible values only, highest accuracy; ties → lower routed share).
- Sets: OD EVEN (selection, in-sample), dev3 EVEN (confirmation, disclosed as inspected this session), P3 held-out families 600 items
  (never trained; an auditor viewed 2 items + family counts during the rev-1 audit — disclosed).
- GATE C3 (pre-registered per set/family): acc(C) − acc(S) template-stratified paired bootstrap 10k seed 0:
  dev3 EVEN CI lb > 0 (disclosed: dev3 EVEN inspected this session); P3 held-out p3.route.constrained_cheapest (300; time/cost
  arithmetic) CI lb > 0; p3.contract.clause_exception (300; reading-dominated) no-harm: CI upper bound ≥ 0 and point ≥ −1 pp.
  Secondary: routed share, declined share, guard-pass rate per guard, per-family table, error typology, broken count.
- C0b (before C3): latency calibration of the routed path vs prompt length on L40S (training-pool items, 10 length bins) → N_len.
- Latency (L40S, -np 1, sequential, 200 stratified OD EVEN items + 10 longest OD EVEN + 10 longest dev3 EVEN + 30 routed items): R1–R3 REQUIRED; raw max reported
  against the 1,000 ms target. Code-generation ability after training: CAP-200 metrics for pg1 vs base (C0 harness).

### C4 — RL with execution reward (only if C3 passes; separate plan + audit)
GRPO-style on the training pool, reward = correct decision after facts (+ small format bonus), KL to pg1; budget decided then.

### C5 — speed (after accuracy is fixed)
n-gram speculation tuning, logprob request restricted to option tokens, merge program+readout requests, dynamic token cap from
elapsed time, measurement on RTX-class GPU if available. Target max ≤ 1,000 ms; accuracy must not drop (paired CI includes ≥ 0).

## 3. Expected effect (estimates, not commitments)
C0/C1 base acceptance likely 30–60 % on computation families (F2). After C2 SFT: +3 to +8 pp on computation-heavy sets (dev3),
+0 to +3 on OD; RL (C4) +2 to +4 more (F3 magnitudes are for math benchmarks; transfer to our items unproven).

## 4. Risks and controls
- Generator overfitting: held-out P3 families are the clean check; no family-specific helpers.
- Planning/reading errors not fixable by code (F3): measured by error typology; guards + fallback prevent regressions.
- Q4_0 degrades program quality: C1 generation already uses Q4_0 (the serving artifact).
- GBNF × speculation incompatibility: speculation is a C5 item only; C1–C3 run without it if incompatible.
- Re-readout bias: facts may push the readout wrong → measured as "broken" count in C3 (paired).

## 5. Budget / stops
PLAN_CODE cap $50 (C1 $25 + C2 $20 + C3 $5) on top of current spend; program cap $500. Each phase: instances self-stop
(selfstop.sh pattern), stop verified. C1 projection > cap → stop and report. C3 gate fail → report, no C4.
No reads of ODD sets or public JevBench.

## 6. Changes from rev 1 (audit findings)
1 Acceptance rule hardened (A1–A4: meta-checked facts, serving readout, facts-did-work condition, placebo control, difficulty bins; G5 bans
boolean/option-label facts). 2 Latency rules R1–R3 (board rules; E14 explicitly replaced, reason stated), hard n_predict cap, honest
routed-item latency (no cross-LoRA KV reuse) → 1,000 ms is a C5 goal. 3 "none" targets from routed-range items, mix ≤ 30 %, none → stage-1.
4 Per-family pre-registered gate on P3 held-out; time helpers added. 5 C0 fixed (CAP-200 slice, before/after capability metrics incl.
unconstrained format compliance) and must complete before C1. Non-blocking: char-bounded PLAN grammar, normalised grounding, ID-number
removal, C1 cost incl. re-readouts, C1 collapse stop rule.
7 (rev 3) R2 = raw ≤ 4.0 s on L40S (source conflict disclosed; safe under both readings) + router length cutoff N_len measured in C0b;
10 longest dev3 EVEN prompts added to the latency set; C3 selection wording = §1; KV-reuse claim removed; A2 split reporting; held-out
exposure disclosed.
Audit rev 3: PASS. Non-blocking notes applied: order C0 → C1 → C2 → C0b (N_len fixed and recorded) → router frozen → any EVEN scoring (C3);
the stage-1 raw time of the longest dev3 EVEN prompt is measured and reported (stage-1 alone ≈ 3.2 s est. at 6,755 tokens: small margin).
