# Root causes and fundamental countermeasures (2026-12-04 22:00 JST)

| # | Recurring problem (symptoms) | Root cause | Fundamental countermeasure | Status |
|---|---|---|---|---|
| R1 | 1-token gap to thinking (~10 pp), not closed by d3/d4 | A single forward pass cannot do deep serial computation (theory + per-template data) | Architecture: computation moved to an executed program path; stage 1 only judges | PLAN_CODE / ROADMAP M3 |
| R2 | d4 worse than d3; collapse runs 4–6 | Several factors changed at once; recipe copied from another setting without testing | One factor at a time; keep the best baseline (d3); ablations A1–A3 | running |
| R3 | Teacher readout mass 0.37 (Qwen) | Probabilities read from one free-form next token; the model's answer wording/tokenisation is not controlled | Labelled options + label-only constrained answer; probabilities over labels only (mass ≈ 1 by construction); label-order bias check | being fixed |
| R4 | Gates written in plans but not enforced (smoke FAIL yet pilot ran; earlier guard false positives) | Gates as prose; runner scripts did not exit on failure | Every gate is code with a non-zero exit that stops the pipeline and triggers self-stop; checked in audits as "is it enforced" | being fixed |
| R5 | Runtime-only failures found on expensive boxes (OOM ×3, pkill self-kill, zsh splitting, capacity, SSO expiry, Metal OOM) | No rehearsal on the target environment; local tests can't see GPU memory, versions, quotas | Mandatory 5-minute dry run on the real box with tiny data before every launch; memory notes (aws-training-ops); `aws sts` check before launches | partly in place |
| R6 | Eval exposure creep (dev3 EVEN inspected; protected test rows printed once) | People/agents look at eval data while analysing | Eval files only via scripts that output aggregates; new never-seen held-out sets (P3 held-out) for claims; disclosure log | in place, keep enforcing |
| R7 | Optimistic cost/time estimates | Estimates from assumptions instead of measurement | Pilot-first policy: measure throughput on ≤ 500 items, then size the run; binding spend cap in a ledger | in place |
| R8 | Audits pass plans but not runtime behaviour | Audits read text/code, not live behaviour | Audit checklist adds "observable in the smoke test?" for every critical assumption | to adopt |
