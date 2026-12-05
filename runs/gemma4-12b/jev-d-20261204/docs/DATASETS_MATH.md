# Math / numeric-reasoning datasets for Qwen3.8-27B -> Gemma-4-12B distillation (2026-12-04)

How we checked: we read license, size, and language tags from the HF API (`huggingface.co/api/datasets/<id>`) and the license from the GitHub API, on 2026-12-04.
- `[V]` = verified that way.
- `[U]` = not verified. These are from memory, or the API returned auth/gated/no tag. Check them before use.

"Content" means what each item ships with: answers, CoT, or programs. "Comm" means commercial use. Lic is the license.

## 1. Dataset table

| Dataset (HF/GH id) | Lic [V/U] | Comm | Size | Content (verifiable?) | Lang | Year | Relevance | Contam. note |
|---|---|---|---|---|---|---|---|---|
| openai/gsm8k | MIT [V] | OK | 7.5k train / 1.3k test | final number + calc-annotated CoT; verifiable | en | 2021 | High (word problems, %) | IS benchmark: use train only |
| ChilleD/SVAMP | MIT [V] | OK | 1k (700/300) | equation + number | en | 2021 | Med | Benchmark; small; train only |
| EleutherAI/asdiv | CC-BY-NC-4.0 [V] | **NC** | 2.3k | formula + answer | en | 2020 | Med | Exclude (NC) |
| MAWPS | [U] (GitHub repo, no clear license) | ? | ~3.3k | equation + answer | en | 2016 | Low-Med | Overlaps with SVAMP/ASDiv; skip |
| deepmind/aqua_rat | Apache-2.0 [V] | OK | ~98k | 5-option MC + rationale; answer letter verifiable | en | 2017 | High (MC readout; %, interest, time) | Test 254: drop it; noisy rationales |
| allenai/math_qa | Apache-2.0 [V] | OK | ~37k | 5-option MC + operation program (DSL, convertible to Python) | en | 2019 | High (MC + program) | Derived from AQuA; dedup against it |
| hendrycks/competition_math (MATH) | MIT [V] (HF copy often DMCA-disabled [U]) | OK | 7.5k train / 5k test | boxed answer + solution | en | 2021 | Low-Med (competition style) | Use train only, minus all MATH-500 items |
| HuggingFaceH4/MATH-500 | no license tag [U] | ? | 500 | answer | en | 2024 | - | Eval only. Never train on it |
| meta-math/MetaMathQA | MIT [V] | OK* | 395k | rephrased GSM8K/MATH + CoT | en | 2023 | Med | GPT-3.5 generated (*ToS); derived from GSM8K/MATH train; heavy duplication |
| project-numina/NuminaMath-CoT | Apache-2.0 [V] | OK | ~860k | CoT + final answer | en | 2024 | Med | Contains amc/aime/olympiad items; decontaminate |
| project-numina/NuminaMath-TIR | Apache-2.0 [V] | OK | ~72k | **Python tool-integrated solutions** + answer | en | 2024 | High (code) | Same as above |
| project-numina/NuminaMath-1.5 | Apache-2.0 [V] | OK | ~900k | CoT + answer + problem_type/source metadata | en | 2025 | Med | Filter on `answer` being numeric |
| nvidia/OpenMathInstruct-1 | "other" (NVIDIA license) [V] | Check terms [U] | 1.8M | **Python code-interpreter solutions**, correctness-labelled (GSM8K/MATH train) | en | 2024 | High (code) | GSM8K/MATH-train based |
| nvidia/OpenMathInstruct-2 | CC-BY-4.0 [V] | OK | 14M | CoT (Llama-3.1-405B) + expected_answer; augmented problems | en | 2024 | Med-High | Authors decontaminated it; re-check anyway |
| nvidia/OpenMathReasoning | CC-BY-4.0 [V] | OK | ~5M rows (CoT / **TIR** / GenSelect) | long CoT + TIR + answer | en | 2025 | Med (hard olympiad; long) | AoPS-derived |
| nvidia/Nemotron-Math-v2 | CC-BY-4.0 / CC-BY-SA-4.0 [V] | OK (SA parts share-alike) | 1M+ | reasoning +/- python | en | 2026 | Med | Check per-subset license |
| open-r1/OpenR1-Math-220k | Apache-2.0 [V] | OK | 220k | R1 long CoT + verified answer | en | 2025 | Low-Med (too long) | Numina-derived |
| SynthLabsAI/Big-Math-RL-Verified | Apache-2.0 [V] | OK | ~250k | answer only (RL-verifiable) | en | 2025 | Med (good teacher inputs) | Mixed sources |
| agentica-org/DeepScaleR-Preview-Dataset | MIT [V] | OK | 40k | answer (+ some solutions) | en | 2025 | Low (AIME/AMC level) | Contains past AIME/AMC |
| zwhe99/DeepMath-103K | MIT [V] | OK | 103k | answer + R1 solutions | en | 2025 | Low (hard) | Authors decontaminated it |
| microsoft/orca-math-word-problems-200k | MIT [V] | OK* | 200k | GPT-4 answer text (not program) | en | 2024 | High (word problems) | *GPT-4 output; answers not gold. Teacher re-label + vote |
| TIGER-Lab/MathInstruct | MIT [V] (sub-sources vary) | Mixed [U] | 262k | **PoT** + CoT hybrid | en | 2023 | High (PoT) | Includes AQuA/MathQA/GSM8K-train PoT; some sources NC |
| TIGER-AI-Lab/Program-of-Thoughts (GH) | MIT [V] | OK | prompts/outputs only | PoT programs for GSM8K/AQuA/FinQA/ConvFinQA/TATQA | en | 2022 | High (style ref) | Outputs on test sets: do NOT train on them |
| reasoning-machines/pal (GH) | Apache-2.0 [V] | OK | prompts | PAL programs (few-shot) | en | 2022 | Med (prompt template) | - |
| next-tat/TAT-QA | CC-BY-4.0 [V] (GH code MIT) | OK | 16.5k Q / 2.7k contexts | table + text, arithmetic derivation + answer + scale | en | 2021 | **High** (finance table) | Test answers hidden; use train |
| FinQA (czyssrs/FinQA; ibm-research/finqa) | MIT (GH) / CC-BY-4.0 (HF) [V] | OK | 8.3k | **DSL program** + answer | en | 2021 | **High** | Benchmark: use train (6.2k) only |
| ConvFinQA (czyssrs/ConvFinQA) | MIT [V] | OK | 3.9k conv / 14k turns | program + answer | en | 2022 | High | Same docs as FinQA; dedup by doc id |
| TabMWP (lupantech/PromptPG) | MIT (code) [V]; data license CC-BY-NC-SA-4.0 per README [U] | **Likely NC** | 38k | table + Q + solution + answer (MC/free) | en | 2022 | High | Confirm data license; probably exclude |
| MultiHiertt (psunlpgroup/MultiHiertt) | MIT [V] | OK | 10.4k | multi-table + text, program + answer | en | 2022 | High | Test hidden; train only |
| HiTab (microsoft/HiTab) | no SPDX on GH; C-UDA per README [U] | Check [U] | 10.7k | hierarchical table QA + aggregation formulas | en | 2021 | Med-High | Verify license |
| yale-nlp/DocMath-Eval | MIT [V] | OK | ~4k | Python program solutions + answer | en | 2024 | High | **It is an eval benchmark**: decontaminate only, don't train |
| deepmind/mathematics_dataset (GH generator) | Apache-2.0 [V] | OK | unlimited (generated) | Q + exact answer | en | 2019 | High for `measurement` (unit conversion, time), `arithmetic`, `probability` modules | Synthetic: generate fresh, low risk |
| TIGER-Lab/TheoremQA | MIT [V] | OK | 800 | answer (+ some programs) | en | 2023 | Low | Eval benchmark: exclude |
| BIG-bench date_understanding (tasksource/bigbench) | Apache-2.0 [V] | OK | ~370 | MC | en | 2022 | Med | Part of BBH eval: do not train; use as format reference only |
| baharef/ToT (Test of Time; ToT-Arithmetic) | CC-BY-4.0 [V] | OK | ~46k (arith ~2.8k [U]) | Q + answer, date/time arithmetic | en | 2024 | High (dates) | Is a benchmark: hold out a split, or regenerate in the same style |
| TimeQA | BSD-3 [U] | [U] | 20k | time-sensitive factual QA | en | 2021 | Low (not arithmetic) | Skip |
| **Japanese** | | | | | | | | |
| juletxara/mgsm (ja subset) / sbintuitions/MGSM_ja | CC-BY-SA-4.0 [V] | OK (SA) | 250 (+8 shots) | answer | ja | 2022 | - | **Eval benchmark**: decontaminate only |
| SakanaAI/gsm8k-ja-test_250-1319 | Apache-2.0 [V] | OK | ~1k | JA translation of GSM8K **test** | ja | 2024 | - | Test-derived: never train on it |
| kfsky/competition-math-japanese | MIT [V] | OK | 10k+ | JA MATH translation + solution | ja | 2024-25 [U] | Med | MATH test may be included: filter by hash |
| Kendamarron/magpie-japanese-math-instruction-17k-qwen2.5-bakeneko-32b-instruct | Apache-2.0 [V] | OK | 17k | synthetic JA math Q + model answer (not gold) | ja | 2025 | Med-High (JA word problems) | Re-label with teacher + vote |
| Kendamarron/magpie-math-japanese-instruction-evolved | Apache-2.0 [V] | OK | 10k+ | same as above | ja | 2025 | Med | Same as above |
| llm-jp / kanhatakeyama wizardlm8x22b-logical-math-coding-sft-ja | Apache-2.0 [V] (generated by WizardLM 8x22B, model license Apache) | OK | 100k+ | synthetic JA logic/math/coding | ja | 2024 | Med | Answers not gold |
| qe2/DAPO-Math-17k-Processed-ja | Apache-2.0 [V] | OK | 17k | answer (integer) | ja | 2025 | Low-Med | DAPO = competition math |
| kunishou/OpenMathInstruct-1-1.8m-ja | "other" (inherits NVIDIA) [V] | Check [U] | 1.8M | JA-translated code solutions | ja | 2024 | High (code, JA) | GSM8K/MATH train based |
| nlp-waseda/JMMLU | CC-BY-NC-ND-4.0 [V] | **NC** | 7.5k | MC | ja | 2024 | - | Exclude (NC; also eval) |
| tokyotech-llm/swallow-math-v2 | Apache-2.0 [V] | OK | 10M+ | rewritten pretraining math text (en) | en | 2025 | Low (pretraining) | - |

We found no permissively licensed, gold-answer Japanese finance or table QA set. Japanese business-style items should be machine-translated by the teacher from TAT-QA, FinQA, GSM8K-train, and the synthetic generators below, then checked by back-solving with a program.

## 2. Recommended mixes

### Purpose 1: short code (target ~30k; each item = problem + <=100-token Python + executed answer)
| Source | Share | Items |
|---|---|---|
| NuminaMath-TIR (filter to short-code-solvable, non-olympiad) | 20% | 6k |
| OpenMathInstruct-1 (correct=True, GSM8K-origin, short code) or OpenMathInstruct-2 GSM-style problems with teacher-written code | 20% | 6k |
| GSM8K train + Orca-Math (teacher writes code; must match gold or majority vote) | 20% | 6k |
| MathQA (convert DSL to Python) + AQuA-RAT (keep MC options) | 15% | 4.5k |
| FinQA/ConvFinQA/TAT-QA/MultiHiertt train (DSL to Python over table) | 15% | 4.5k |
| DeepMind mathematics_dataset (measurement, probability, arithmetic; freshly generated) | 5% | 1.5k |
| Japanese: MT of the above (teacher) + Kendamarron magpie-ja (re-labelled) | 5% (+ JA copies inside other rows) | 1.5k |

### Purpose 2: numeric business-decision skills (target ~40k)
| Skill bucket | Sources | Share |
|---|---|---|
| Table/text finance QA (aggregation, % change, ratio) | TAT-QA, FinQA, ConvFinQA, MultiHiertt train | 25% |
| %/discount/tax/interest/budget word problems | GSM8K train, Orca-Math, MetaMathQA (GSM-part), AQuA/MathQA "gain" and "general" categories | 25% |
| Multiple choice (A–E, yes/no, 0–4 readout) | AQuA-RAT, MathQA. Also turn free-form items into MC/yes-no with teacher distractors, e.g. "Is the cost > budget?" | 15% |
| Dates/time differences | ToT-Arithmetic-style items generated in-house with `datetime` (don't use ToT test); DM mathematics `measurement__time` | 10% |
| Unit conversion, thresholds/tiers | DM mathematics `measurement__conversion`; templated tier/threshold generators (tax brackets, shipping tiers) | 10% |
| Probability/expectation ("at least one", EV) | DM mathematics `probability__*`, MathQA probability, NuminaMath-1.5 problem_type=Probability with numeric answers | 5% |
| Japanese mirror (JA translation of the above + JA magpie) | teacher MT, back-verified by program | 10% (in addition, could mirror up to 30% of the set) |

Exclude: ASDiv, JMMLU (NC), TabMWP (likely NC; check first), MATH-500, TheoremQA, DocMath-Eval, MGSM, BBH and other eval sets.

## 3. Filters (in order)
1. **License gate.** Drop NC/ND sets. Keep share-alike (SA) sources tagged per item. Keep a per-item `source` and `license` field.
2. **Answer-verifiable only.** The gold answer must parse to a number, fraction, MC letter, or yes/no. Run the teacher's program in a sandbox (timeout 2s, no imports beyond `math`, `fractions`, `datetime`, `itertools`, `statistics`). The result must match gold within relative tolerance 1e-4, after normalising for % and scale. Where there is no gold answer (Orca, magpie), take the majority of 4 teacher samples and keep the item only if >=3 of 4 agree.
3. **Short-program feasible.** Program must be <=100 tokens (Gemma tokenizer), have no loops over 1e6, and print a single value. Drop items whose solution needs proofs or symbolic manipulation beyond `fractions`.
4. **Dedup.** Normalise: NFKC, lowercase, numbers replaced by `<N>`, whitespace collapsed. Then (a) drop exact SHA-256 duplicates; (b) drop MinHash near-duplicates (13-gram, Jaccard >=0.8) across sources (e.g. MathQA vs AQuA, MetaMath vs GSM8K, ConvFinQA vs FinQA by doc id).
5. **Decontamination, by hash only.** A script computes hashes of normalised text for: GSM8K test, MATH test (5k) + MATH-500, MGSM/gsm8k-ja-test, AQuA test, FinQA/TAT-QA/ConvFinQA/MultiHiertt dev+test, TheoremQA, DocMath-Eval, BBH date_understanding, ToT test, and **our eval sets**. It emits only the {sha256 of the full normalised question, the set of sha256 of its 13-gram shingles}. Drop a training item if its full hash matches or it shares >=3 shingle hashes (>=1 for short questions). The eval files are read only by the hashing script and are never printed, opened by a human, or shown to the teacher. Store only the hash lists, not the eval text.
6. **Length/format.** Final student target is a short code block + answer in the readout format (choice / yes-no / 0–4). Drop teacher outputs over the token budget.
