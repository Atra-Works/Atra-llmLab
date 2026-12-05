# Project knowledge base (accumulated findings; newest first). Each entry: finding · evidence · implication.

## K20 (2026-12-05) Gold of external datasets is noisy: AQuA teacher-vs-gold 0.910, but blind adjudication of 80 disagreements → teacher right 55, gold right 7, neither 5, broken 13. One global accuracy gate halted a healthy run → gates per source/format, calibrated by adjudication. Own converter bug: grid distractors used gold_str decimals (fractions → dec 0 → gold rounded, 4/13→"0"); always validate gold-option text == gold value. Truncation at 8192 think tokens: AQuA 7.2 % vs pool 0.5 %.

## K19 (2026-12-05) A2 (aux thinking-CE, clipped then ×γ) is worse than d3 everywhere: OD −2.5 [−4.3,−0.5], dev3 −5.0 [−8.0,−2.0], P3 held-out −2.8 [−5.0,−0.8]; yes/no band ↑ (dev3 20.6 % vs 17.1). With K13, any extra loss on top of d3's soft KL hurts → d5 = d3 objective only; gains must come from better teacher targets/data (M1). Reading a stopped box's disk: detach root → attach to a temp t3 in the same AZ (snapshot of 300 GB is hours) → S3 → reattach.

## K18 (2026-12-05) EBS volumes restored/cloned from snapshots lazy-load from S3 on first read → vLLM stuck loading an 18 GB checkpoint for 25+ min. Always prewarm (parallel dd/fio of model + venv) before serving; now in serve.sh.

## K17 (2026-12-05) Session independence: SSO expiry / SSH drops must not stop runs → instance role atra-m1-worker (S3 bucket atra-m1-teacher-<aws-account> + SSM + tag-scoped ec2 start/stop), systemd Restart=always workers, S3 sync of outputs/ledger, on-box coordinator and self-stop; Mac only fetches. IAM role/bucket creation is allowed in this account (SCP permits).

## K16 (2026-12-05) Prefix reuse (program pass continues scoring prompt) + prefix caching: 332 → 459 items/h (INT4, K=4); cache hit only ~20 % (hybrid model caches at block boundaries). Program cap 140: truncation 9.5 %, grammar violations 0, acceptance (pre-A3) 32 % items / 24 % samples, median 78 tok. Full M1 ≈ 129 instance-h ($322–386).

## K15 (2026-12-04) Qwen3.8-27B teacher on 1×L40S: INT4 (W4A16) = FP8 on decisions (agree 100 %, |Δp| 0.003) at 1.7× throughput (520 items/h, KV-bound); Bonsai Q2_0 worse (mass 0.84, KL 0.22, slower on llama.cpp). Server becomes prefill-bound without prefix reuse; teacher temp 2.2; program acceptance 14 % (100-token cap truncation). Full set ≈ 142 instance-h on INT4.

## K14 (2026-12-04) Noul (yes/no) must be DECISIVE: board scores P(yes) in (0.2, 0.8) as wrong (abstention)
- Evidence: argmax accuracy hides it. Yes/no board-rule accuracy (EVEN, raw T=1): d2 57.8 / 41.3 % (band 40 / 58 %), d4 64.7 / 53.4,
  d3 80.1 / 77.4 (band 11 / 17 %), A1 76.5 / 81.6 (OD / dev3). Public JevBench proxy: d2 hard yes/no 22 of 38 in band (stock 5) →
  yes/no I 12.9 vs stock 59.1 → d2 capability 64.4 < stock 72.9.
- Implication: every eval reports board-rule accuracy per type; yes/no band rate is a gate; calibration temperature must not push P(yes)
  into the band (T > 1 flattens; d3's T_global 1.90 would be harmful for yes/no) → per-type T with a band-miss constraint (e_calib.py).
## K13 CE (full-vocab gold) on top of KL hurts, esp. 0–4 score items (A1: OD −2.7 [−4.5,−0.9], dev3 −3.5 [−6.5,−0.5]; score −7/−9) → no CE in d5.
## K12 d4 (distill2 recipe on big pool) worse than d3; d3 (think-gated soft KL) transfers zero-shot (+4.5 on held-out P3 families vs base).
## K11 Qwen teacher readout: free next-token after "Answer: " fails (mass 0.37); labelled options + label-only constrained answer → mass 0.9999;
   Qwen writes " A" (space-attached) — prefix must end without a space for letters; digits need the space.
## K10 Gates must be code with non-zero exit; `| tee` swallows exit codes (use pipefail).
## K9 vLLM Qwen3.8-27B-FP8 on one L40S: ~130 gen tok/s in the pilot (≈4–5 effective concurrent seqs) — KV space after 27 GB weights is the
   suspected limit; INT4 / Ternary-Bonsai-2 A/B pending.
## K8 Base Gemma writes correct but over-long programs (C0: 96/106 correct when finished; 120-token cap → exec 31 %); unconstrained format P
   compliance 9 % → grammar + SFT required.
## K7 Thinking fails on injection items (18–46 %) where 1-token is 86–89 % → never route injection to thinking/programs; exclude from aux data.
## K6 Single forward pass cannot do deep serial computation (theory + per-template gap +18…+47 pp) → program path.
## K5 L40S memory: batch-1 4k Gemma-12B LoRA peaks ~42.9 GiB; aux full-vocab logits OOM → chunked lm_head+softcap CE from hidden states.
## K4 Collapse of readout mass came from objective + coherent drift (T4); per-sample clip does not stop it; d3 recipe with run-7 exclusion trains stably.
## K3 Template-disjoint eval: train acc 0.9 vs eval 0.8 = transfer gap; diversity of families drives zero-shot (P3 held-out is the clean check).
## K2 Teacher pool used budget 1536 (8.4 % truncated); eval-side think records at 768 truncate 36–44 %.
## K1 Board caps: adj p50 ≤ 1.233 s (raw ≤ ~0.54 s), tokens ≤ 2,870/decision (12B), 10-s rule (measured vs adjusted ambiguous → use raw ≤ 4 s).
