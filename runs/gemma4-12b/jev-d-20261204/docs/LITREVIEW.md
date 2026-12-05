# LITREVIEW: getting 1-token (no visible CoT) decisions close to thinking accuracy

Date: 2026-12-04. Setting: Gemma-4-12B-it student, LoRA r16, 1-token readout must take ≤ ~0.5 s on one GPU with a prompt of ≤ ~2,870 tokens.
Current gap: thinking (budget 1536) scores 91%, 1-token scores 80%. The gap is concentrated on multi-step arithmetic/aggregation items (+20–47 pp). It is small on lookup/classification. On prompt-injection items, thinking is *worse* than 1-token.

Citation policy: every arXiv id below was located during this review (search result or abstract page) unless marked **[unverified]**. "Unverified" means cited from memory: the id or numbers were not re-checked. Numbers come from abstracts or search snippets unless stated otherwise. I did not read the full tables of most papers.

---

## 1. Theory: what one forward pass can compute vs CoT

**Key findings**
- **Feng et al. 2023, "Towards Revealing the Mystery behind CoT"** (arXiv:2305.15408, NeurIPS 2023). Bounded-depth transformers cannot directly output correct answers for basic arithmetic/equation tasks unless model size grows super-polynomially with input length. Constant-size models *can* solve them by emitting CoT. The same holds for a class of DP problems. In experiments, models trained to answer directly consistently fail.
- **Merrill & Sabharwal 2023/24, "The Expressive Power of Transformers with Chain of Thought"** (arXiv:2310.07923, ICLR 2024). With no CoT, transformers sit in (uniform) TC0. O(log n) CoT steps add little (still within L). A linear number of steps recognizes all regular languages. A polynomial number corresponds to P.
- **Li, Liu, Zhou, Ma 2024, "CoT Empowers Transformers to Solve Inherently Serial Problems"** (arXiv:2402.12875, ICLR 2024; id seen in search results, content from memory). With T CoT steps, a constant-depth transformer can simulate circuits of size T, so CoT buys *serial* depth. Without CoT, constant depth only gives parallel (AC0/TC0-like) computation.
- **Pfau, Merrill, Bowman 2024, "Let's Think Dot by Dot"** (arXiv:2404.15758). Filler tokens can add hidden *parallel* computation, but transformers stay in TC0 even with polynomially many fillers. Learning to use fillers needs specific, dense supervision.
- **Saunshi et al. 2025, "Reasoning with Latent Thoughts: On the Power of Looped Transformers"** (arXiv:2502.17416, ICLR 2025). A k-layer block looped L times nearly matches a kL-layer model on synthetic reasoning. T loops can simulate T CoT steps. Looped LMs have worse perplexity but are competitive on reasoning.
- **Empirical counterpart: Sprague et al. 2024, "To CoT or not to CoT?"** (arXiv:2409.12183, ICLR 2025). A meta-analysis of more than 100 papers plus 20 datasets × 14 models finds CoT gains concentrated on math/symbolic tasks. About 95% of CoT's MMLU gain comes from items containing "=". CoT mainly helps *symbolic execution*, and it underperforms a symbolic solver. Practical upshot: apply CoT selectively.
- **Liu et al. 2024, "Mind Your Step (by Step)"** (arXiv:2410.21333, ICML 2025). CoT can lower accuracy by up to 36.3 pp absolute (o1-preview vs GPT-4o) on some task types. This is consistent with your observation that thinking hurts on injection items.

**Applicability**
- Your gap profile is what the theory predicts. Lookup/classification fits in one pass. Multi-step arithmetic/aggregation needs serial depth that a fixed 1-token pass (Gemma-12B has a fixed number of layers, roughly 48) can only approximate, through memorized shortcuts or parallel tricks that hold for small operand counts.
- Expect a hard ceiling on the arithmetic families unless you add (a) serial compute (latent steps or loops), or (b) move the computation out of the model and into the prompt (precomputed aggregates). Prefill is parallel and cheap under your 2,870-token budget.
- Filler/pause tokens add width (parallel compute), not depth. They are unlikely to fix long serial chains.

## 2. Distilling CoT into no-CoT answers

**Key findings**
- **Hsieh et al. 2023, "Distilling Step-by-Step!"** (arXiv:2305.02301, Findings ACL 2023). Rationales are used as a multi-task auxiliary target (predict label + predict rationale); at inference the model outputs only the label. A 770M T5 beats few-shot 540B PaLM on ANLI with 80% of the data, and standard fine-tuning cannot match it even with 100%. With unlabeled data only, the student beats the teacher LLM on 3 of 4 datasets. This is the most directly applicable recipe: rationale generation is a *training-only* auxiliary head/task.
- **Deng et al. 2023, "Implicit CoT via Knowledge Distillation"** (arXiv:2311.01460). The student is trained to "emulate" the teacher's CoT hidden states vertically (across layers) instead of emitting tokens. It solves multi-digit (about 5×5) multiplication with no CoT, where standard training fails, at no-CoT speed.
- **Deng, Choi, Shieber 2024, "Stepwise Internalization"** (arXiv:2405.14838). Start with explicit-CoT training, then remove CoT tokens from the front stage by stage. GPT-2 Small reaches up to 99% on 9×9 multiplication, while standard training fails beyond 4×4. Mistral-7B reaches over 50% on GSM8K with no intermediate steps (the explicit-CoT Mistral is substantially higher, so a gap remains). Even when full internalization fails, the method shortens CoT while keeping accuracy.
- **Yu, Xu, Weston, Kulikov 2024, "Distilling System 2 into System 1"** (arXiv:2407.06023). Run System-2 methods (Rephrase-and-Respond, S2A, Branch-Solve-Merge, CoT) on *unlabeled* data, filter by self-consistency, and fine-tune the model to output the final answer directly. Several methods distill well, sometimes beating the System-2 teacher at much lower cost. **Explicit failure case: CoT on complex math (GSM8K) does not distill into System 1.** This matches your arithmetic gap.
- **Bai et al. 2025, "Why Can't Transformers Learn Multiplication?"** (arXiv:2510.00184). Standard fine-tuning converges to a local optimum without the needed long-range dependencies: below 1% on 4×4 multiplication for 2–12 layers. The ICoT model works by caching and retrieving partial products via attention. **An auxiliary loss where a linear probe predicts the running sum** gives the needed inductive bias and solves the task (reported about 99–100%) *without CoT supervision*. The authors note the fix is task-specific.
- **Yu 2024, "Do LLMs Really Think Step-by-step in Implicit Reasoning?"** (arXiv:2411.15862). Probing Qwen2.5-72B prompted to answer directly shows it barely computes intermediate results when there is more than one step, yet it is often right (pattern experience). A model *trained* with stepwise internalization does compute intermediates. Implicit CoT is fragile to problem format.
- **Lin et al. 2025, "Implicit Reasoning in Transformers is Reasoning through Shortcuts"** (arXiv:2503.07604, Findings ACL 2025). Implicit step-by-step reasoning emerges and generalizes OOD on *fixed-pattern* data. On *unfixed-pattern* data the model overfits to patterns and generalizes poorly. SOTA LLMs show the same limitation. **This is the main warning for you**: heterogeneous templates/families may lead to shortcuts rather than internalized computation.
- **Tsilivis, Joshi, Medvedev, Kempe, Srebro 2026, "Learning through Internalization"** (arXiv:2606.20937, NeurIPS 2026). Provably, gradual CoT removal lets a model learn parity, which is hard to learn without CoT supervision. Some semiautomata classes are harder to internalize. **Internalization can progressively degrade OOD performance.**
- **Li et al. 2025, "Small Models Struggle to Learn from Strong Reasoners"** (arXiv:2502.12143). Small students learn better from shorter or simpler CoT. Mix-Long/Mix-Large distillation gives more than 8 pts on MATH/AMC for Qwen2.5-3B. Relevant when choosing which traces (length) to distill.
- **Ma et al. 2025, "Reasoning Models Can Be Effective Without Thinking"** (arXiv:2504.09858). For R1-distilled models, NoThinking (empty think block) uses 2–5× fewer tokens. It is competitive at pass@k and better under tight token budgets (AMC23, 700 tokens: 51.3 vs 28.9 pass@1, per a secondary summary).
- Hybrid think/no-think SFT work (arXiv:2510.12680 "Demystifying Hybrid Thinking"; arXiv:2511.03408 "3TF"). No-think modes leak reasoning, and mixing think and no-think data interacts asymmetrically. I did not verify the accuracy tables.

**Applicability**
- Expect System-2→System-1 self-distillation (your own thinking traces → 1-token label) to recover a good part of the gap on non-arithmetic families. Expect little recovery on long aggregation (Yu et al. 2024 failure case, theory §1).
- Stepwise internalization shows the most success on arithmetic, but in *narrow, fixed-format* synthetic tasks with full fine-tuning and many epochs. Transfer to a 12B LoRA-r16 student with many templates is unproven. Lin et al. 2025 predicts shortcuts.
- The running-sum auxiliary probe (Bai et al.) is cheap and directly targets "aggregation", provided you can extract intermediate quantities (partial sums or counts) for those families.

## 3. Latent / continuous reasoning with a 1-token output

**Key findings**
- **Coconut, Hao et al. 2024** (arXiv:2412.06769). The last hidden state is fed back as the next input embedding ("continuous thought") with a curriculum that replaces CoT steps. GPT-2 on GSM8K: Coconut 34.1% vs CoT 42.9% (still below CoT; numbers via secondary summary and an independent reproduction, 34.2 vs 42.0). On ProsQA (search-heavy planning): 97.0% vs 77.5% CoT, with 14.2 vs 49.4 tokens.
- **Critique: Zhang et al. 2025/26, "Do Latent Tokens Think?"** (arXiv:2512.21711, EMNLP 2026). Coconut latent tokens are largely insensitive to steering and lack reasoning-critical information. On MMLU and HotpotQA Coconut exploits dataset artifacts. The authors call it "pseudo-reasoning".
- **CODI, Shen et al. 2025** (arXiv:2502.21074). One model is both teacher (explicit CoT) and student (continuous CoT). An L1 loss aligns hidden states at the token before the answer across all layers. It is the first implicit method to match CoT-SFT on GSM8K at GPT-2 scale (about 3.1× compression), without a multi-stage curriculum.
- **SIM-CoT, Wei et al. 2025** (arXiv:2509.20317). Step-level supervision of each latent step stabilizes training: +8.2% over Coconut (GPT-2), +3.0% over CODI on LLaMA-3.1-8B. Abstract claim: it "closes the gap" to explicit CoT on LLaMA-3.1-8B. This is the closest evidence at your scale.
- **KaVa** (arXiv:2510.02312): distills a compressed teacher KV-cache into latent thoughts. **Latent-SFT** (arXiv:2510.15522): matches explicit SFT on GSM8K with chains up to 4× shorter (1B scale). I did not verify their tables.
- **Pause tokens, Goyal et al. 2023** (arXiv:2310.02226, ICLR 2024). Appended learnable `<pause>` tokens give gains on 8 of 9 tasks for a 1B model (+18% EM SQuAD, +8% CSQA, +1% GSM8K), **but mainly when used in both pretraining and fine-tuning**. Fine-tuning-only gains are milder and sometimes negative. Each task has its own optimal number of tokens.
- **Recurrent depth, Geiping et al. 2025** (arXiv:2502.05171). A 3.5B model (Huginn, 800B tokens) iterates a recurrent block at test time. With enough iterations it reaches compute comparable to 50B params, with large gains on reasoning. It requires pretraining with this architecture.
- **Retrofitted recurrence, McLeish et al. 2025** (arXiv:2511.07384, NeurIPS 2025). Converts pretrained LMs (1B scale: OLMo-2-1B, Llama-3.2-1B) into depth-recurrent models with a depth curriculum. On math this beats plain post-training at equal compute. **Shapiro 2026** (arXiv:2608.11233) retrofits recurrence into Qwen2.5-0.5B. An *adapter* budget (6M params over frozen base) ties full-block training (83.8 vs 84.0%). The model extrapolates to about 1.5× the supervised depth and beats a scratchpad model beyond the trained horizon (53% vs 2.5%) while answering 7.6× faster. But zero-shot verbal transfer was minimal, and new skills hit catastrophic interference.
- Survey: **Li et al. 2025, "Implicit Reasoning in LLMs: A Comprehensive Survey"** (arXiv:2509.02350). It notes inconsistent evaluation and the shortcut critique as an open problem.
- Compressed CoT (Cheng & Van Durme 2024, "CCoT", arXiv:2412.13171 **[unverified]**): dense contemplation tokens produced autoregressively. Same latency class as Coconut.

**Latency for your setting (my estimates, not from papers)**
- Prefill of about 2.9k tokens for a 12B bf16 model on one H100-class GPU takes roughly 0.1–0.2 s. One extra decode step (KV-cached) costs about 15–30 ms.
- Pause/filler tokens appended to the prompt are prefilled in parallel: 32–64 of them add a few % to prefill time, effectively free.
- Coconut/CODI-style latent steps are sequential decode steps. About 4–8 latent steps (≈ +0.1–0.2 s) likely fit in 0.5 s. 20+ steps do not.
- Looping the middle layers L times multiplies those layers' prefill cost. A 2× loop over a third of the layers is about +33% prefill. This is feasible only with retrofitting work, and the evidence is from models of 1B or smaller.

**Applicability**
- Only the pause-token and few-latent-step variants fit both the latency budget and a LoRA workflow.
- CODI/SIM-CoT-style alignment is the most credible 2025 evidence that latent steps can approach CoT at 8B scale. It needs custom generation code (feeding back hidden states), and the shortcut critique applies.

## 4. When to think: calibration, selective prediction, cascades, early exit

**Key findings**
- **Gupta et al. 2024, "LM Cascades: Token-level uncertainty and beyond"** (arXiv:2404.10136, ICLR 2024). Deferral rules based on token-level uncertainty quantiles beat sequence-level ones, and adding intermediate-layer embeddings helps further. For a 1-token answer, length bias disappears. Max-prob or margin of the answer-token distribution is the natural deferral signal.
- **Lugoloobi et al. 2026, "LLMs Encode Their Failures"** (arXiv:2602.09924, COLM 2026). Linear probes on *pre-generation* activations predict success. Routing with them cuts inference cost by up to 70% on MATH while exceeding the best single model.
- **"Think Less, Code Better"** (ICLR 2026; arXiv id not located). A single-forward-pass probe-guided router selects the prompt style (CoT vs direct among 12). It is indistinguishable from the best fixed style in 7 of 8 settings and beats CoT where CoT hurts.
- **"Temporal Predictors of Outcome in Reasoning LMs"** (arXiv:2511.14773). Correctness is linearly predictable after only a few reasoning tokens. This supports "start thinking, early-exit".
- **AdaptThink** (arXiv:2505.13417, EMNLP 2025) uses RL to choose think vs no-think: −53% length and +2.4% accuracy on R1-Distill-1.5B. **Thinkless** (NeurIPS 2025; arXiv id **[unverified]**, I believe 2505.13379) uses two control tokens and DeGRPO and cuts long-thinking use by 50–90% on MATH-500/GSM8K.
- Sprague et al. (above): CoT can be applied selectively with almost no loss, and the "=" heuristic predicts where CoT helps on MMLU.
- Self-knowledge/calibration: Kadavath et al. 2022, "LMs (Mostly) Know What They Know" (arXiv:2207.05221 **[unverified]**). Early exit across layers: CALM (arXiv:2207.07061 **[unverified]**) and LayerSkip (arXiv:2404.16710 **[unverified]**). These reduce compute but do not add reasoning, so they are not useful for closing an accuracy gap.

**Applicability**
- If any escalation path is allowed outside the 0.5 s budget (async or batch), a calibrated cascade is the single most reliable way to approach 91%. Route items with low 1-token margin, or arithmetic families flagged by a cheap probe or a regex such as "=", digits, or aggregation verbs, to thinking. **Never escalate injection-like items**, because thinking is worse there. A probe trained on "thinking correct ∧ 1-token wrong" learns exactly the gain region.
- If the 0.5 s budget is absolute for every item, routing can still pick *which 1-token variant* to use, for example a pause-token or latent-step variant only for arithmetic families, which spends the budget where it matters.

## 5. Data: diversity, template families, curriculum

**Key findings**
- Lin et al. 2025 (arXiv:2503.07604). Fixed-pattern data lets implicit reasoning generalize, while unfixed patterns cause shortcut overfitting. Implication: *within* each arithmetic family, regular step structure helps internalization. *Across* families, diversity helps robustness but may cut implicit-reasoning generalization.
- Wang et al. 2024, "Grokked Transformers are Implicit Reasoners" (arXiv:2405.15071, NeurIPS 2024). Implicit reasoning over parametric facts appears only after grokking (long training past overfit). OOD composition fails while comparison succeeds. The ratio of inferred to atomic facts drives generalization.
- Shapiro 2026 (arXiv:2608.11233). Training on verbal renderings reached 79–86% but **zero-shot transfer across renderings was minimal**. Template diversity in training, not hope for transfer, is what covers renderings.
- Stepwise curricula (Deng 2024; Coconut; McLeish 2025 depth curriculum) consistently beat one-shot removal of CoT. CODI is the exception: a single-stage self-distillation that avoids curriculum forgetting.
- Mix distillation (arXiv:2502.12143). Mixing short and long traces beats pure long traces for weaker students.
- Hsieh 2023 and Yu 2024 both get large gains from *unlabeled* inputs labeled by the System-2 teacher. Volume of in-distribution inputs matters more than gold labels.

**Applicability**
- Split eval by *family held out* vs *template held out* to measure whether gains are internalized computation or memorized templates.
- Generate many paraphrased renderings per arithmetic family (diverse surface, fixed computational skeleton). Use a curriculum from 1–2 operand aggregations up to the full count.

## 6. Practical training details

**Key findings**
- **Forward vs reverse KL:** Wu et al. 2024, "Rethinking KL in KD for LLMs" (arXiv:2404.02657, COLING 2025). For LLM KD, neither mode-seeking nor mean-seeking behavior actually shows up. FKL and RKL share the same optimum and converge given enough epochs. FKL fits the head early and RKL the tail. Adaptive KL (a mix) works best. For a K-way answer distribution (K ≤ ~5–10), FKL and RKL differ little. Soft targets matter more than which KL you pick. Related: GKD/on-policy distillation (Agarwal et al., arXiv:2306.13649 **[unverified]**) and MiniLLM (arXiv:2306.08543 **[unverified]**).
- **Soft vs hard targets:** System-2 teachers give an *empirical* distribution over answers (vote shares across k thinking samples). Training on that distribution with KL (plus CE on the gold label when available) carries the teacher's uncertainty, which supports calibration for §4. Label smoothing hurts distillation and erases logit-geometry information (Müller, Kornblith, Hinton 2019, arXiv:1906.02629 **[unverified]**). If you use smoothing, smooth only over the *valid answer tokens*, never the full vocabulary.
- **Readout-slot mass and first-token mismatch:** Wang et al. 2024, "My Answer is C" (arXiv:2402.14499, Findings ACL 2024). First-token probabilities often disagree with the text answer: mismatch above 60% for Llama-2-7B-Chat, largely driven by refusals and preamble tokens. Follow-up "Look at the Text" (arXiv:2404.08382, COLM 2024): text answers are more robust to option reordering. I found no paper that specifically reports "mass collapse" at a trained readout slot. The closest evidence is these mismatch results. Mitigations: (1) report the total probability on valid answer tokens per item and alert if it is below ~0.9; (2) compute the loss on the renormalized answer-token subset plus a small term pushing total valid mass toward 1; (3) at inference, take the argmax over the restricted answer-token set.
- **LoRA vs full fine-tuning:**
  - Biderman et al. 2024, "LoRA Learns Less and Forgets Less" (arXiv:2405.09673). Full fine-tuning learns perturbations of 10–100× higher rank than typical LoRA. A gap remains on math continued pretraining. High-rank LoRA can match full fine-tuning on instruction-tuning data.
  - Thinking Machines, "LoRA Without Regret" (blog, Sept 2025, thinkingmachines.ai/blog/lora). LoRA matches full fine-tuning for RL even at rank 1, but underperforms on SFT datasets that exceed its capacity. Apply LoRA to *all* layers including MLPs. The optimal LR is about 10× the full fine-tuning LR.
  - Shapiro 2026: a 6M-param adapter installs a recurrent mechanism as well as full-block training does.
  - Implication: internalizing new serial computation through large SFT is the regime where r16 is most likely capacity-limited. Try r64–128 on attention+MLP before concluding a method fails.

---

## Ranked techniques to try

Ranked by (expected gain on the 11-pt gap) × (probability it works) / cost, under the hard 1-token, 0.5 s constraint.

| # | Technique | Expected effect | Cost | Risk |
|---|---|---|---|---|
| 1 | **Precompute aggregates in the prompt** (deterministic tool/code computes the counts, sums, and comparisons the arithmetic families need, and inserts them as structured fields; train the 1-token readout on that format). Sprague 2024: CoT gains are symbolic execution, and a solver does better. Theory §1: one pass can't do long serial arithmetic. | Largest available on the arithmetic families (potentially most of the +20–47 pp on them). Zero inference latency beyond prefill. | Low–medium (feature engineering per family, retraining). | Requires knowing which quantities matter. Doesn't help unseen aggregation types. May be "out of scope" if the task must be solved by the model. |
| 2 | **System-2 → System-1 self-distillation with soft labels**: run Gemma-12B thinking (k=4–8 samples) over a large *unlabeled* pool of in-distribution prompts. Keep items where the majority vote is stable (and agrees with gold when present). **Exclude injection-family items or use 1-token/gold labels there.** Train the 1-token readout with KL to the vote distribution plus CE (Yu 2024; Hsieh 2023). | +3–6 pp overall (my estimate), mostly from mid-difficulty and lookup-plus-one-step items. Little on long aggregation (Yu 2024 failure case). Also improves calibration for #5. | Medium (teacher generation of about 1.5k tokens × k per item, offline). | Teacher errors propagate. Injection items get worse if not excluded. Template shortcuts (Lin 2025) if the pool is narrow. |
| 3 | **Rationale-as-auxiliary-task + hidden-state alignment** (Distilling step-by-step multi-task loss; CODI-style L1 alignment of the readout position's hidden states, all layers, between student (no trace) and teacher (same model with trace in context)). Training-only, inference unchanged. | +1–4 pp over #2 (estimate). CODI matches CoT at GPT-2 scale, but evidence at 12B is thin. | Medium (two forward passes per example, ~1.5k extra tokens in training). | LoRA r16 capacity. Alignment may conflict with the readout loss. Gains could be template-specific. |
| 4 | **Auxiliary intermediate-quantity probe loss on arithmetic families** (Bai 2025): linear heads on mid-layer hidden states predict running sums or counts or partial results at chosen positions. | Targeted gain on aggregation items with small operand counts. Unknown at 12B. | Low–medium (needs intermediate labels, which you can compute programmatically). | Task-specific. May not help beyond the depth the network can represent. |
| 5 | **Stepwise internalization curriculum** (Deng 2024) for arithmetic families only. Train with short explicit traces, then remove leading steps over stages until only the answer token remains. Combine with family-level operand-count curriculum and many paraphrased renderings. | Possibly large on fixed-structure arithmetic families. Mistral-7B GSM8K >50% shows partial success at scale. | Medium–high (multi-stage training, many epochs). | Shortcut learning on varied templates (Lin 2025). OOD degradation (Tsilivis 2026). Forgetting other families; mix data. |
| 6 | **Learned pause tokens in prompt** (append 16–64 trainable `<pause>`/reserved-token embeddings before the readout; train via LoRA plus trainable embeddings). | Small, +0–2 pp (Goyal 2023: fine-tuning-only gains are mild). Adds parallel, not serial, compute (Pfau 2024). | Low; latency ≈ +1–3%. | May give no gain. Needs dense supervision to learn to use the tokens. |
| 7 | **Few-step latent reasoning (CODI/SIM-CoT, 4–8 continuous steps) before the 1-token answer.** | Highest ceiling among in-budget model-side methods. SIM-CoT claims parity with explicit CoT on LLaMA-3.1-8B GSM8K. | High (custom training and inference loop). +0.1–0.2 s latency (estimate). | Training instability. Pseudo-reasoning/shortcut critique (arXiv:2512.21711). Serving complexity. |
| 8 | **Loss and capacity hygiene** (cheap, do alongside the others): KL to soft answer distributions; no full-vocab label smoothing; renormalized loss over valid answer tokens plus a valid-mass monitor; LoRA on attention+MLP with rank 64–128 and LR about 10× full fine-tuning. | Removes avoidable losses (+0–2 pp). Makes #2–#5 a fair test. | Low. | Minimal. Higher rank may forget more (Biderman 2024). |

**Conditional (only if an out-of-budget path is allowed):** a calibrated cascade. 1-token by default. Escalate to thinking when the answer margin is low or a pre-generation probe (Lugoloobi 2026) flags it. Hard-block escalation on injection-like items. This is the most reliable route to ~89–91% at a fraction of the thinking cost.

**Suggested order:** #8 → #2 (with #4 on arithmetic) → #1 if allowed → #3 → #5/#7 only if the arithmetic gap persists. Always evaluate per family, on held-out *templates* and held-out *families* separately.
