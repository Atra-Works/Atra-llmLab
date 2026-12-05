# Literature review: program-aided decisions for Gemma-4-12B (LoRA r16, llama.cpp Q4_0)

Date: 2026-12-04. Scope: when and how to make a 12B student emit a short program (Python subset, typed DSL, or function call), execute it, append the computed facts, and then give a 1-token decision.

Verification legend:
- **[V]**: I located the arXiv/venue page in this session and confirmed the number from the abstract or a search snippet of the paper.
- **[V-abs]**: confirmed from the abstract only. Per-dataset numbers were not checked.
- **[U]**: from memory and not re-verified in this session. Check before you quote it.

Baseline facts for our setting: 1-token readout is about 80%. Thinking is about 91%. The gap sits in arithmetic, aggregation, dates and thresholds. A GBNF single-expression with a grounding guard gave +16 pp on synthetic items but only +3 pp on real hard items. On real hard items the expression was usable only about 25–40% of the time.

---

## 1. Program-aided reasoning: when code beats CoT

### Findings
| Work | id / year | Reported result |
|---|---|---|
| PAL (Gao et al.) | arXiv 2211.10435, ICML 2023 [U] | Codex PAL vs CoT on GSM8K: 72.0 vs 65.6. On GSM-Hard (large numbers): 61.2 vs 23.1. Code wins most where the numbers are big or awkward. [U] |
| Program of Thoughts (Chen et al.) | arXiv 2211.12588, TMLR 2023 [V-abs] | About +12% on average over CoT across 5 math word problem sets and 3 financial sets (FinQA, ConvFinQA, TAT-QA), few-shot and zero-shot. With self-consistency it reaches SoTA on math and near-SoTA on finance. |
| Chain of Code (Li et al.) | arXiv 2312.04474, ICML 2024 oral [V] | 84% on BIG-Bench Hard, +12 over CoT. Lines that the interpreter cannot run are emulated by the LM (the "LMulator"), which mixes semantic and numeric steps. |
| Binder | arXiv 2210.02875, ICLR 2023 [U] | SQL/Python with neural-call extensions for table QA (WikiTQ, TabFact). Best results there used no task-specific fine-tuning. [U] |
| FinQA / TAT-QA | arXiv 2109.00122 / 2105.07624, 2021 [U] | Gold answers come as small DSL programs (add/subtract/divide/greater, table-sum/average). Retriever plus program generator is the standard design. Most errors are in retrieval and grounding, not in the operators. [U] |
| API-assisted code for tables | arXiv 2310.14687, 2023 [V-snippet] | On WikiTQ, SQL beat Python. The authors attribute this to shorter programs being easier to generate. |
| To CoT or not to CoT (Sprague et al.) | arXiv 2409.12183, ICLR 2025 [V] | Meta-analysis of 100+ papers plus 20 datasets × 14 models. CoT helps mainly on math and symbolic tasks. Its gain is mostly in **execution**, and handing a planned formal problem to a symbolic solver beats CoT. |
| Table-R1 (Jin et al.) | arXiv 2506.06137, 2025 [V-abs] | Program-based table reasoning for small LMs: layout self-supervision, then GRPO with **text fallback**. At least +15% over LLaMA-8B on 4 table benchmarks. |
| TAREX (AAAI 2026), ReasonTabQA/TabCodeRL (arXiv 2601.07280, 2026), MATA (arXiv 2602.09642, 2026) | [V-title only] | Code-driven RL or multi-agent CoT+PoT+SQL for table QA. I did not check their numbers. |

### When code beats CoT
- **Wins:** multi-step arithmetic, large or awkward numbers, aggregation over tables (sum, count, argmax, filter), date arithmetic, comparisons against thresholds, and exact enumeration. This is the execution part of reasoning (PAL GSM-Hard, PoT finance, Sprague et al.).
- **Ties or losses:** semantic judgement, rule interpretation, commonsense, and choosing *which* rule or row applies. These are planning and grounding problems. Code fixes calculation errors, not reading errors. Chain of Code exists because pure code fails on semantic sub-steps.
- **Takeaway for us.** Our residual gap (arithmetic, aggregation, dates, thresholds) is exactly code's winning zone. Our failure mode differs, though. Only about 25–40% of real-hard programs were usable, so the bottleneck is **planning and grounding**, not execution. A single GBNF expression forces the model to plan the whole computation in one shot without any reasoning, which is the worst case for planning.

---

## 2. Training 7–14B models to write correct programs

### Findings
| Method | id / year | Reported result |
|---|---|---|
| TinyGSM (SFT on synthetic programs) | arXiv 2312.09241, 2023 [V] | 12.3M GPT-3.5 generated problems with Python solutions (about 1.8B tokens). A 1.3B generator plus a 1.3B verifier reaches 81.5% on GSM8K, above its 77.4% teacher. Large-scale synthetic program SFT works even at tiny scale. |
| MAmmoTH (hybrid CoT+PoT SFT) | arXiv 2309.05653, 2023 [U] | Hybrid CoT/PoT instruction tuning beats CoT-only SFT by large margins on math at 7–34B. [U] |
| ToRA (SFT on interleaved rationale and code, plus output-space shaping) | arXiv 2309.17452, ICLR 2024 [V] | +13–19 points on average over open models. ToRA-7B scores 44.6 on MATH. Code-pretrained variants are about 5 points better. ToRA-Code-34B reaches 50.8 on MATH. |
| STaR / RFT (rejection-sampling FT) | arXiv 2203.14465 / 2308.01825 [U] | Keep the samples whose answers are correct and fine-tune on them. Gains are steady but grow with the number of *distinct* correct reasoning paths. For programs, add an execution check: the program runs and its result equals the gold answer. |
| CodeRL | arXiv 2207.01780, 2022 [U] | Actor-critic with unit-test rewards for program synthesis. |
| RLEF (Gehring et al., Meta) | arXiv 2410.02089, ICML 2025 [V] | PPO over multi-turn code attempts with public-test feedback in the loop and private tests as the reward. Large solve-rate gains for Llama-3.1-8B and 70B on CodeContests that transfer to HumanEval+/MBPP+. I did not check the exact 8B numbers. |
| Self-Debugging | arXiv 2304.05128, 2023 [U] | The model explains its code and reads execution traces to repair it. Large gains on Spider/TransCoder/MBPP, and it is most useful when there is execution feedback. [U] |
| ToRL | arXiv 2503.23383, 2025 [V] | RL from the base model with a code interpreter and no SFT. Qwen2.5-Math-7B scores AIME24 43.3 (+14 over RL without tools), AIME25 30.0, and 62.1 average. |
| ReTool (ByteDance Seed) | arXiv 2504.11536, ICLR 2026 [V] | Cold-start SFT on code-interleaved traces, then PPO with interleaved sandbox execution. Qwen2.5-32B scores 67.0 on AIME24 after 400 steps vs 40.0 for text-only RL after 1080 steps. |
| ZeroTIR | arXiv 2505.07773, NeurIPS 2025 [V-abs] | RL from base models (Qwen2.5 7B/32B) with spontaneous Python use. Accuracy rises with training steps, code-use frequency and response length. Beats tool-free ZeroRL. |
| SimpleTIR | arXiv 2509.02479, ICLR 2026 / NeurIPS 2025 [V] | Multi-turn TIR RL is unstable because tool outputs push the model into low-probability tokens. The fix is to **filter trajectories with "void turns"**, i.e. turns with neither code nor an answer. Qwen2.5-7B base goes from 22.1 to 50.5 on AIME24. |
| ToolRL | arXiv 2504.13958, 2025 [U] | Reward design for tool calls: format plus fine-grained correctness of name, parameter names and values. GRPO beats SFT on tool-use benchmarks. [U on numbers] |
| Tool-Star | arXiv 2505.16410, 2025 [V-abs] | Cold-start SFT (54K) followed by multi-tool self-critic RL with a hierarchical reward. |
| OTC-PO | arXiv 2504.14870, 2025 [V] | RL reward for correct answers that use fewer tool calls. Cuts calls by up to 68% with about the same accuracy. Different paper versions report different figures. |

### What gives the biggest gains at 7–14B
1. **A cold-start SFT on executed programs, then RL with execution or verifiable reward (GRPO/PPO)** gives the largest and most consistent gains in 2025–2026 (ReTool, ToRL, SimpleTIR, Table-R1). SFT alone gets the format and the basic skill. RL fixes the "program is valid but wrong or ungrounded" mode, which is our 25–40% usability problem.
2. **Rejection-sampling FT with execution checks** is the cheapest large gain and the natural first step. Sample K programs per training item from the teacher or the student, execute them, and keep a program only if its output leads to the gold decision. This is effectively one offline round of RL.
3. **Synthetic programs from our own data generator** (the TinyGSM pattern). The generator knows the true computation, so it can emit gold programs directly. Risk: this teaches the generator's templates. Our +16 pp synthetic vs +3 pp real gap is precisely this distribution shift. Mix in rejection-sampled programs on real items.
4. **Self-debugging at inference** (one retry on an exception) is cheap when programs are about 50 tokens. Repair is only possible for crashes, not for wrong-but-running programs.

### How this applies to us
- A LoRA r16 student is enough for format plus skill SFT. TIR papers use full fine-tuning, so with LoRA RL expect smaller gains and use a higher rank (32–64) for the RL stage if possible. **[inference, unverified]**
- Our reward is verifiable: the final decision (choice, yes/no, 0–4) against gold. Use GRPO with reward = decision correct, plus a small reward for parsing and executing, minus a penalty when a literal is not grounded in the state.
- Apply SimpleTIR's lesson: drop rollouts whose program does not parse or whose tool-output turn is empty.

---

## 3. Format adherence and correct use

### Findings
| Work | id / year | Reported result |
|---|---|---|
| Let Me Speak Freely? (Tam et al.) | arXiv 2408.02442, EMNLP 2024 Industry [V-abs] | Strict format constraints (JSON mode, format instructions) degrade reasoning, and tighter constraints cause larger drops. Mitigation: answer in natural language, then convert to the format. |
| dottxt rebuttal "Say What You Mean" | blog.dottxt.ai/say-what-you-mean.html, 2024 [V-snippet] | With proper prompts, structured generation matched or beat unstructured: GSM8K 0.78 vs 0.77, Last Letter 0.77 vs 0.73, Shuffle Object 0.44 vs 0.41. The drop came from prompt design, not from constraints as such. |
| JSONSchemaBench | arXiv 2501.10868, 2025 [V-snippet] | Constrained decoding improved downstream tasks by up to 4%, including GSM8K. |
| CRANE | arXiv 2502.09061, ICML 2025 [V] | Expressivity argument: a strictly constrained grammar limits reasoning. Fix: free reasoning, then a constrained final segment, via an augmented grammar. Up to +10 pp on GSM-Symbolic and FOLIO. |
| Thinking Before Constraining ("In-Writing") | arXiv 2601.07525, 2026 [V-abs] | Unconstrained reasoning until a trigger token, then constrained decoding. Up to +27% over natural generation. Trigger strategies prevent the constraint from starting too early. |
| Grammar-aligned decoding (ASAp) | arXiv 2405.21047, 2024 [U] | Token masking distorts the model's distribution. Adaptive sampling corrects for this. |
| XGrammar | arXiv 2411.15100, 2024 [V] | Splits tokens into context-independent ones (precomputed mask) and context-dependent ones. Up to 100x lower per-token CFG latency and near-zero end-to-end overhead. XGrammar-2 (arXiv 2601.04426, 2026) adds dynamic grammars and reports llguidance overheads of about 250 µs to more than 1 ms per token for complex tool formats. |
| Outlines | arXiv 2307.09702, 2023 [U] | FSM-indexed regex/CFG masking. |
| CodeAct | arXiv 2402.01030, ICML 2024 [U] | Python as the action format beats JSON/text tool calls by up to about 20% success. Code composes multiple operations in one action. [U] |

### DSL vs Python
- Python: the model's prior from pretraining is strongest, and it composes well (CodeAct, PoT). The risks are a large surface area, sandboxing, and room for the model to write numbers instead of looking them up.
- Typed DSL / function calls: short programs (SQL beat Python on WikiTQ because it was shorter), easy to check with a grammar and types, and easy to execute safely. The risk is that the model has never seen the DSL, so it depends entirely on SFT.
- **Compromise (recommended):** a *restricted Python subset* that uses our own pure functions. Examples: `days_between(d1,d2)`, `sum_col(T3,"amount",where=...)`, `pct(a,b)`, `ge(x, RULE_7.threshold)`. It reads like Python, so it benefits from the code prior, but parsing it through `ast` with a whitelist gives DSL-level safety and typing.

### Argument grounding
None of the papers above solves this directly; this is my design inference. The main failure in our earlier attempt was programs that were not usable, which in practice means wrong or invented operands. Recommended mitigations:
- **Reference, do not copy.** Pre-extract the state into addressable ids (`T2.r4.price`, `D_contract_end`, `R7.threshold`), with a deterministic parser over our structured state. The program may only use those ids plus small integer constants. This turns number transcription, which is error-prone, into id selection, which is a classification. It is the FinQA/TAT-QA pattern, where the program operates on retrieved cell references.
- Grounding guard: every numeric literal must appear in the state (we already do this) and every id must resolve. On failure, fall back.
- Type checks: date minus date gives days, money compared with money, and so on. Reject type errors and fall back.

### Verification and fallback
- Execute → if there is an exception, a type error, an unresolved id or a timeout, do one self-debug retry if the budget allows, otherwise fall back to the plain 1-token readout or to thinking.
- Optional consistency gate: if the program's derived verdict and the 1-token readout agree, answer at once. If they disagree, escalate to thinking. This is a cascade, and cascade_sim.py in this directory may already cover it.

### How this applies to us
- Our real-item failure (GBNF single expression, usable 25–40%) is consistent with CRANE and Tam et al. The grammar forced one-shot planning with no slot to reason. Fix: allow a **short free "plan" segment** (≤20–30 tokens, e.g. "need: days from D_start to D_end; compare to R7") before the constrained program, then constrain only the program. Alternatively, make the program multi-line so each line is one step: `a = ...; b = ...; ok = a >= b`.
- Constraining the multi-line program with GBNF is fine. In the literature the accuracy cost comes from constraining the *reasoning*, not the code.

---

## 4. When to call the program

| Work | id / year | Reported result |
|---|---|---|
| SMART | arXiv 2502.11435, ACL Findings 2025 [V-abs] | Metacognitive data that interleaves parametric steps with tool steps. 24% fewer tool calls and over 37% better performance. 7B models match GPT-4/70B on its benchmarks. |
| When2Call | arXiv 2504.18851, NAACL 2025 [V-abs] | Benchmark for whether to call a tool. Preference-optimisation training beats SFT for this decision. |
| Steering between code and text | arXiv 2410.03524, ICLR 2025 [V-abs] | None of 7 steering methods reliably decides when to write code. Models sometimes write text when code is needed, and vice versa. |
| CodeSteer | arXiv 2502.04350, ICML 2025 [V-abs] | A fine-tuned Llama-3-8B guide (SFT + DPO) steers GPT-4o between code and text. SymBench average rises from 53.3 to 86.4. |
| LLM agents already know when to call tools | arXiv 2605.09252, NeurIPS 2026 [V-abs] | Tool necessity is linearly decodable from hidden states before generation (AUROC 0.89–0.96 across 6 models). Probe&Prefill cuts calls by 38% at a cost of 1.7% accuracy. |
| OTC-PO | arXiv 2504.14870, 2025 [V] | RL that rewards fewer calls without losing accuracy. |
| Table-R1 mix-paradigm GRPO | arXiv 2506.06137 [V-abs] | Learns to fall back to text when code is not needed. |

### How this applies to us
- Cheapest options: (a) a **learned first-token router**, where the model's first output token is either `<prog>` or the decision itself, trained with labels from "did the program help on this item". (b) A **linear probe on the prefill hidden state** (2605.09252), which adds almost no latency because we already run the prefill. The llama.cpp embeddings endpoint would need a hook, or we can run the probe offline from logged states.
- Label routing from data: for each train item, compare 1-token correctness with program-path correctness. Items that are correct without a program and correct with one are "don't care". Route to the program only when the readout is wrong and the program is right, or when the readout's confidence is low.
- The 1-token readout's own confidence (top-1 probability margin) is a strong free routing feature. The cascade work in this directory can serve as the baseline.

---

## 5. Speed (target ≤1,000 ms per decision)

- **Short programs.** 20–80 tokens on a 12B Q4_0 model at roughly 40–80 tok/s on one GPU is about 0.3–1.5 s of decode. This estimate is mine, not measured. Keep the plan plus program under about 60 tokens, and use ids, not numbers, which shortens both.
- **Prompt-lookup / n-gram speculation.** llama-server supports draft-free `--spec-type ngram-simple | ngram-map-k | ngram-mod | ngram-cache` (llama.cpp docs/speculative.md, 2026 builds) [V]. Flag names changed across versions (`--draft-max` became `--spec-draft-n-max`). Speculative checkpointing was merged in April 2026 (PR #23269) [V]. Copy-heavy outputs, such as ids and column names copied from the state, are the best case for n-gram drafts. Prompt Lookup Decoding (Saxena, 2023, GitHub) and LLMA (arXiv 2304.04487) report about 2–3x on copy-heavy generation [U]. Check that GBNF and speculation work together in your build. Some builds disable or slow speculation when a grammar is active. **[U: test it]**
- **Constrained decoding overhead.** XGrammar shows near-zero overhead in vLLM/SGLang. llama.cpp's GBNF sampler is slower on large grammars, though for small grammars and short outputs the overhead is usually small. llguidance overhead runs 250 µs to more than 1 ms per token for complex formats (XGrammar-2 paper) [V]. For about 60 tokens, that is at most about 60 ms. Keep the grammar small: a fixed function whitelist and an id regex.
- **Execution.** Run in-process: parse with `ast` against a node and function whitelist, then evaluate with a tiny interpreter over pure functions. This takes microseconds to milliseconds, versus 50–200 ms for a subprocess or container sandbox (my estimate). No `exec` of arbitrary Python.
- **KV reuse.** The program, its result and the answer continue the same sequence. Append the "facts" line and decode 1 token, without re-prefilling the long state (use `cache_prompt` / slot reuse).
- **Routing reduces the average.** If only about 30–40% of items take the program path, the mean latency stays near the 1-token baseline.

---

## Ranked design recommendation

**1. Format.** Use a restricted-Python step list over **state ids**, preceded by an optional ≤25-token free plan. Example:
```
<plan>days from contract end to today vs 30-day rule</plan>
<prog>d = days_between(D.contract_end, D.today); ok = le(d, R7.days)</prog>
```
The executor appends `<facts>d=23; ok=True</facts>`, and then the model emits the 1-token decision. The function set covers about 15–25 primitives: arithmetic, pct, sum/avg/count/max with `where`, date diff/add, compare, and lookup. Literals are restricted to small integers.

**2. Training method, in order.**
  a. **SFT** on (i) gold programs emitted by our data generator and (ii) **rejection-sampled, executed and verified** programs from the teacher on real items. Keep only programs whose facts lead to the gold decision. Also train on "no-program" examples so the model learns routing.
  b. **GRPO with verifiable reward** (decision correctness + valid parse/exec − ungrounded penalty, with void and invalid trajectories filtered SimpleTIR-style), on real-distribution items. This is where the usable-program rate should rise from about 30% toward 70%+. **[expectation, unverified]**

**3. Adherence mechanism.** Use GBNF only on the `<prog>` span (function whitelist plus id regex). Leave the plan free, as CRANE and In-Writing do. Add an id-resolution guard, a type check and a timeout, plus one self-debug retry if latency allows. On failure, fall back to the 1-token readout, or escalate to thinking.

**4. Routing.** Make the first decoded token the router (`<prog>` vs the answer), trained on outcome-based labels. Add the readout margin as a gate. Optionally, try a hidden-state probe (2605.09252).

**5. Speed.** Run the executor in-process with `ast`, keep the KV cache across the facts injection, use n-gram speculation for id copying (test it with the grammar on), and keep plan plus program under 60 tokens.

**Expected gain (my estimate, not from the literature):** +4 to +8 pp over the 80% readout on the real distribution after SFT with rejection sampling. GRPO could add another +2 to +4 pp, ending at roughly 86–91%, i.e. most but probably not all of the thinking gap. The mean latency estimate is about 300–700 ms with routing.

**Risks:**
- Generator-template overfitting, as shown by the +16 vs +3 pp gap. Mitigate with rejection-sampled real-item programs and evaluation on real items only.
- The gap may be partly planning or reading (which rule applies) that code cannot fix (Sprague et al.).
- LoRA r16 may limit RL gains.
- GBNF and speculation may interact badly in llama.cpp.
- Routing errors: calling the program when it is not needed can flip correct readouts. Gate it with the readout margin and require agreement or escalation.
- Q4_0 quantisation may hurt program precision more than the 1-token readout. Check the usable-program rate under Q4_0 against bf16.
