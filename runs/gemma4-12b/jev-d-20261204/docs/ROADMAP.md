# ROADMAP — from now to the final JevBench submission (2026-12-04 20:30 JST, draft for PM)

## Goal (single sentence)
Maximise JevBench Capability (Intelligence + Calibration) within the board caps (adj p50 ≤ 1.233 s, ≤ 2,870 tokens/decision, 10-s rule)
by (a) stronger ZERO-SHOT 1-token judgement and (b) a fast, high-quality external MATH/program path, i.e. maximise correct decisions per second.

## Where we are (EVEN sets; d3 = current best)
| System | OD EVEN | dev3 EVEN | P3 held-out (zero-shot) | latency |
|---|---|---|---|---|
| base 1-token | 78.2 | — | 88.3 | p50 0.18 s |
| d3 1-token | 80.7 | 79.0 | 92.8 | p50 0.18 s |
| base thinking 768 (reference, not deployable) | 91.2 | 87.1 | — | 5–20 s |
Gap to close: ~10 pp, concentrated in computation families (+18…+47 pp) → program path; rest = judgement transfer → stage-1.

## Milestones, metrics and gates
| M | Deliverable | Gate (pre-registered, EVEN + held-out only) | Est. cost / time |
|---|---|---|---|
| M1 Teacher | Qwen3.8-27B teacher run: option probabilities on pool + P3 + math-derived decision items; ≥4 short (≤100 tok) facts-only programs per computation item; Japanese + English | teacher acc ≥ 95 % on pool items with code gold; program acceptance (G1–G5, A2–A4) ≥ 30 % on computation families | $40–60 / 4–6 h |
| M1b Math data | DATASETS_MATH mix (20–60k, licence-clean, decontaminated by hash) converted to our formats (choice / yes-no / 0–4 + programs) | licence + decontam report; format check 100 % | $0 local / 2–4 h |
| M2 Stage-1 (zero-shot) d5 | d3 recipe (think-gated soft targets, KL) with Qwen option-distribution teacher + math decision items + P3 families; recipe choices informed by A1–A3 | d5 − d3 CI lb > 0 on dev3 EVEN AND on P3 held-out; no family < −3 pp | $35 / 3 h |
| M3 Program path pg | sequence-level KD on shortest verified Qwen/Gemma programs (filtered), CAP-200 before/after; router τ_p + N_len (C0b) | CAP-200: exec ≥ 90 %, fact-correct ≥ 80 %, median ≤ 60 tokens; system (d5 + pg) − d5 CI lb > 0 on dev3 EVEN and P3 route family; R1–R3 latency | $45 / 4 h |
| M4 RL (optional) | GRPO with execution-correct + length reward on pg (and/or stage-1) | M3 metrics improve, paired CI lb > 0 | $60–100 / 6–10 h |
| M5 Serve & calibrate | per-type T (E), latency/cost measurement (F) on the pinned Q4_0 artifact; speed work toward ≤ 1,000 ms (speculation, option-only logprobs, merged requests) | p50 adj ≤ 1.233 s, every item ≤ 4.0 s raw, tokens ≤ 0.8 × cap; calibration metrics not worse than d3 | $10 / 2 h |
| M6 Final (H) | one-shot dev3 ODD + OD ODD + public proxy read #2; submission package | PLAN_JEV v4 T1 (vs d2 on dev3 ODD, CI lb ≥ +6) reported as is | $15 / 2 h |

## Side track (diagnostic, approved): A1–A3 ablations of d3 vs d4 → decide M2 recipe details (CE, aux, epochs).

## Decision points for the PM
D1 approve M1 (Qwen teacher infra + cost); D2 approve the math mix (after DATASETS_MATH); D3 after M2/M3 results: go to M4 RL or straight to M5;
D4 go to M6 (one-shot finals). Every milestone plan is audited (SubAgents) before spending.

## Expected outcome (estimate, not a commitment)
Stage-1 +2…+5 pp (M2) and program path +3…+8 pp on computation-heavy sets (M3) → EVEN system accuracy ≈ 85–89 % at p50 ≈ 0.2 s,
routed items ≈ 1–3 s → the 1,000 ms target is the M5 engineering goal.
