# Literature review: KD for Gemma-4-12B student (1-token decisions, short facts-only code)
Date: 2026-12-04. Tags: **[V]** = located and checked by web search this session; **[M]** = cited from memory, ID believed correct but **not re-verified** this session; **[U]** = claim/number unverified.

## 1. Token-level vs sequence-level KD vs self-generated SFT vs RL
- **On-policy distillation (Thinking Machines blog, 2025) [V]** https://www.thinkingmachines.ai/blog/on-policy-distillation/ — student samples, teacher scores each token, per-token reverse KL. Mode-seeking, reduces exposure bias. Cites Qwen3 tech report (Table 21): OPD 74.4% AIME'24 at ~1,800 GPU-h vs RL 67.6% at ~17,920 GPU-h; TM's own replication ~70% (numbers via secondary summary, **[U]** against the original). Requires **the same tokenizer** (teacher log-probs on student tokens).
- Qwen3 technical report, arXiv 2505.09388 (2025) **[M]** — small Qwen3 models trained by off-policy then on-policy logit distillation from larger Qwen3; reported better than RL at much lower cost.
- MiniLLM (reverse KL), arXiv 2306.08543 (2023/ICLR'24) **[M]**; GKD (generalized/on-policy KD), arXiv 2306.13649 (ICLR'24) **[M]** — on-policy + reverse/JSD beats supervised KD and SeqKD on summarisation/translation/GSM8K at small scale (T5); gains are largest when the student's own samples drift.
- Follow-ups 2026: token-level analysis of sampled-token reverse-KL OPD, arXiv 2608.25643 **[V title only]**; "Divergence controls entropy in distillation", arXiv 2610.03529 **[V title only]**; KL-with-control-variate OPD, arXiv 2605.07865 **[V title only]**. Takeaway (from titles/snippets): divergence choice governs student entropy — relevant to calibration of 1-token outputs.
- Sequence-level KD: Kim & Rush, arXiv 1606.07947 (2016) **[M]**; DeepSeek-R1, arXiv 2501.12948 (2025) **[M]** — SFT on ~800k R1 samples made Qwen/Llama 7–70B distills that beat RL on the same small base (paper's own claim: distilling > RL directly on small models).
- STaR arXiv 2203.14465 **[M]**; RFT (Yuan et al. 2023, arXiv 2308.01825) **[M]** — self-generated filtered SFT works but plateaus at the student's pass@k ceiling.
- RL/GRPO (DeepSeekMath arXiv 2402.03300 **[M]**): sharpens what is already reachable; most expensive per point gained.

**Regime summary:** same tokenizer → on-policy reverse-KL distillation is the best compute/accuracy trade (strong evidence, 2025). Different tokenizer → SeqKD (SFT on teacher outputs, filtered for correctness) is the default; follow with RLVR or same-tokenizer self-OPD to fix exposure bias. RFT/STaR is the right tool when outputs are verifiable (code execution!) and you want to stay on-distribution.

## 2. Cross-tokenizer distillation
- ULD, arXiv 2402.12030 (2024) **[M]** — OT/sorted-probability Wasserstein loss, tokenizer-agnostic; modest gains over SeqKD.
- DSKD, arXiv 2406.17328 (EMNLP'24) **[M]**; DSKD key-query extension arXiv 2603.22056 (2026) **[V]** — reports DSKD variants "drastically outperform" ULD.
- MinED (FuseLLM token alignment), arXiv 2401.10491 **[M]**; Multi-Level OT arXiv 2412.14528 **[V]**; Contextual Dynamical Mapping arXiv 2502.11104 **[V]**; CoT2Align arXiv 2502.16806 **[V]**; cross-tokenizer likelihood scoring arXiv 2512.14954 **[V]** (DialogSum: DSKD 30.3 vs ULD 28.1 w/o SFT; 32.8 vs 32.2 with SFT — i.e. **once SFT is included, gaps shrink to <1 pt**); X-Token arXiv 2605.21699 **[V]**; ACTD arXiv 2608.29662 **[V]**; cross-tokenizer on-policy distillation arXiv 2609.34738 **[V title only]**.
- **Verdict:** they work, but typical gains over plain SeqKD are ~0.5–2 points on generation tasks; engineering cost is high. **For your 1-token decision task the problem disappears**: map the teacher's option probabilities (A/B/yes/no) onto the student's option tokens — that is exactly the soft-target KD you already ran (+4.5 pp). For code, SeqKD is the practical default.

## 3. Capacity gap / stronger teacher not always better
- Mirzadeh et al. TA-KD, arXiv 1902.03393 (AAAI'20) **[M]** — big gaps hurt; intermediate "teacher assistant" helps.
- "Small Models Struggle to Learn from Strong Reasoners", arXiv 2502.12143 (ACL Findings 2025) **[V]** — learnability gap for ≤3B students; long CoT / large teachers not reliably better; Mix Distillation (long+short, large+small teacher) fixes it. Effect is **weaker at 7–14B**; a 12B student is generally able to absorb a 27B teacher.
- Practical reading for you: the 27B Qwen teacher (98–99%) vs Gemma-thinking (91%) — label correctness dominates for classification targets; 7 pp of label noise is large. Use the stronger teacher's *answers/probabilities*; keep outputs short/simple so the learnability-gap concern (style/length, not accuracy) doesn't bite. Self-distillation (Gemma thinking → Gemma no-think) has a tokenizer advantage (enables OPD) and style match, but caps you at ~91%. **[U]** No 2024–26 source located that directly measures 12B-from-27B cross-family gap on classification.

## 4. Short / efficient reasoning and code
- L1 / LCPO, arXiv 2503.04697 (COLM 2025) **[V]** — RL with length-target reward; precise length control, generalises OOD; 1.5B model.
- Kimi k1.5 long2short, arXiv 2501.12599 (2025) **[M]** — length penalty RL + shortest-rejection-sampling + model merging; large token reductions with small accuracy loss.
- TokenSkip, arXiv 2502.12067 (2025) **[M — search did not return it]** — SFT on CoTs with low-importance tokens pruned; controllable compression ratio.
- Mix Distillation (2502.12143) **[V]** — shorter traces are more learnable for smaller students.
- **For ≤100-token code:** (a) SeqKD on teacher programs *filtered* by execution correctness and by length ≤100 tokens (rejection sampling, shortest-correct-of-k); (b) optionally RLVR/GRPO with reward = executes & correct − λ·max(0, len−100) (LCPO-Max style). Base Gemma is already correct but long, so this is a style/length problem → shortest-correct self-samples (RFT) alone may suffice and avoids tokenizer issues.

## 5. Soft targets for classification answers
- Hinton et al. KD arXiv 1503.02531 **[M]**; Müller et al., "When does label smoothing help?" arXiv 1906.02629 (2019) **[M]** — LS improves calibration but erases inter-class similarity information and makes LS-trained teachers worse distillers. KD transmits *per-example* uncertainty; LS is uniform. Your +4.5 pp (soft) vs ±0 (hard mix) is consistent.
- Calibration: forward KL to teacher probabilities tends to preserve teacher calibration; reverse-KL/mode-seeking objectives lower entropy (2610.03529 title [V]) → may over-confident 1-token outputs. **[U]** No 2024–26 LLM-scale numbers located for LS vs KD on 1-token answers; temperature T>1 on teacher option logits is standard practice.

## Decision table
| Capability | Recommended teacher | Method | Evidence strength | Risks |
|---|---|---|---|---|
| 1-token decisions | Qwen3.8-27B (98–99%) option probabilities, temperature-tuned; optionally ensemble with Gemma-thinking probs | Forward-KL on option-token distribution (restricted vocabulary, sidesteps tokenizer mismatch) + small CE on gold label; template diversity for zero-shot generalisation | **Strong** (own +4.5 pp; Hinton/Müller; GKD/MiniLLM) | Teacher's systematic errors copied confidently; teacher miscalibration (check ECE of teacher first); reverse-KL variants over-sharpen; overfitting to synthetic templates |
| Short code (≤100 tok) | Qwen3.8-27B programs **filtered** by execution + length; plus Gemma self-samples (shortest-correct-of-k) | SeqKD/RFT on filtered shortest-correct programs → optional GRPO with exec-reward + length penalty (LCPO-Max style). Skip cross-tokenizer logit KD (ULD/DSKD) — gains ~≤1 pt after SFT | **Medium** (DeepSeek-R1 distill, Kimi long2short, L1; cross-tokenizer comparisons) | Qwen coding style/idioms mismatch Gemma (learnability gap, weaker at 12B); exposure bias (no OPD across tokenizers); length penalty → reward hacking (skipping facts); RL cost/instability with LoRA |
| Fallback same-tokenizer path | Gemma-thinking (self) | On-policy reverse-KL distillation (TM 2025) after SeqKD | Strong for method, weak for accuracy ceiling (91%) | Caps accuracy at teacher's 91% |
