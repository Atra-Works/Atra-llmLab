# PLAN_M1 — teacher data and math data, decided from first principles (rev 2, 2026-12-04 21:00 JST; §8 supersedes)
PM approved M1/M1b (D1/D2) on condition of this first-principles plan, final selection with reasons, and audit PASS before execution.

## 1. First-principles decomposition of the objective
Objective: maximise JevBench Capability = mean(Intelligence I, Calibration C) subject to caps (adj p50 ≤ 1.233 s; tokens/decision ≤ 2,870
for 12B; per-item time rule). I = chance-corrected accuracy per type (choice / yes-no / score, equal thirds), tier-weighted (hard 0.4).
Under the caps the median decision is a 1-token readout (stage 1); a minority (< 45 %) may take a program path (≤ 4.0 s raw).

Per-item correctness = P(stage-1 correct) on direct items, P(program path correct) on routed items. Our error sources (measured):
| Error | Evidence | Needed element | Necessary? |
|---|---|---|---|
| E1 judgement / reading / rule errors that transfer poorly to unseen formats | d3 80.7 vs think 91.2 on non-computation families; zero-shot gain d3 +4.5 on held-out | (a) higher-quality teacher distribution, (b) task-family diversity, (c) soft-target KL objective | YES (largest share of items) |
| E2 multi-step computation (arithmetic, aggregation, dates, thresholds, probability) | think − d3 = +18…+47 pp on computation templates; theory: single pass cannot do deep serial computation | (d) program generator (short, correct), (e) executor + guards, (f) router | YES |
| E3 miscalibration | T_d3 = 1.90 (over-confident raw); C axis = half of the headline | (g) calibrated soft targets + per-type T (M5) | YES (cheap) |
| E4 thinking failure modes (injection) | think 18–46 % on inj.* vs d3 86–89 % | (h) never copy thinking behaviour into stage 1 on injection; exclude injection from program/aux data | YES (as a constraint) |
| E5 format / readout failures | mass ≥ 0.98 in all evals | none | NO |

Inputs each element needs:
- (a) a teacher whose answers are more accurate than Gemma thinking (91 %): Qwen3.8-27B-FP8 measured 98.5 % (synthetic val) / 98.9 % (OD) in
  PLAN_PHASE2 → USE. Cross-tokenizer ⇒ only option probabilities (stage 1) and sequences (programs) can be transferred (LITREVIEW_KD).
- (b) diversity: new decision families beyond our 91 templates. External math/finance/table data converted to decision formats adds
  numeric-judgement families → USE, capped (≤ 35 % of stage-1 data) to limit domain shift.
- (d) program supply: verified short programs on computation-heavy items → teacher-written (Qwen + Gemma), execution-verified, shortest kept.
- Japanese: OD/JevBench contain a multilingual share and ~36 % of our pool is ja → keep ~10 % ja in each set (teacher-translated, program-verified).
Elements judged NOT necessary now (and why): RL (M4; only after SFT/KD baselines exist), cross-tokenizer logit KD (ULD/DSKD: small gain
for large engineering cost, LITREVIEW_KD §2), thinking at inference (violates caps), very hard competition math (AIME-level; not our item
distribution, long programs).

## 2. Final dataset selection (commercial-use licences only; train splits only)
| Source | Licence [verified in DATASETS_MATH] | Use | Why kept |
|---|---|---|---|
| GSM8K train | MIT | P, D | everyday arithmetic word problems; gold answers |
| MathQA | Apache-2.0 | P, D (choice) | multiple-choice + operation programs |
| AQuA-RAT train | Apache-2.0 | D (choice) | 5-option numeric choice = our choice format |
| NuminaMath-TIR (subset: GSM-/AMC-style, program ≤ 100 tok after teacher rewrite) | Apache-2.0 | P | verified tool-integrated programs |
| FinQA / ConvFinQA / MultiHiertt train | MIT | P, D | table+text finance with programs — closest to business decisions |
| TAT-QA train | CC-BY-4.0 | P, D | table+text QA |
| DeepMind mathematics_dataset (generator: arithmetic, measurement/units, time, probability, comparison) | Apache-2.0 | P, D | fresh generated items, exact gold, no contamination |
| Dates: our own generator in ToT style (no ToT items) | own | P, D | date arithmetic with exact gold |
| Japanese: teacher-translated mirror of the above (10 %), answers re-verified by program | derived | P, D | ja share |
Excluded: OpenMathInstruct-1/2 (NVIDIA licence terms not verified), MathInstruct (possible NC sub-sources), Orca-Math (non-gold answers;
re-labelling cost; revisit only if supply short), ASDiv/JMMLU/TabMWP (NC), any benchmark test/dev split, MATH (competition level).

## 3. Datasets built (sizes)
- P-set (programs): ~30k source items → teacher programs; expected ≥ 9k accepted (≥ 30 %).
- D-set (decision-format items for stage 1): ~40k items converted to choice (numeric options = gold + 3–4 near-miss distractors from
  common error programs), yes/no ("Is X ≥ threshold?" with balanced thresholds), score 0–4 (tier buckets of the computed value); gold from
  the dataset answer; ~10 % ja.
- Plus the existing pool (teacher_all 15,643, P3 4,124, Phase-B 7,028) relabelled by the Qwen teacher (option probabilities).

## 4. Teacher procedure (M1)
- Qwen3.8-27B-FP8 on vLLM (same config as runs/cotgen: max-model-len 16384, prefix caching), thinking ON, temperature 0.6, 4 samples/item.
- Stage-1 targets: per item, mean of the 4 samples' option probabilities read out after thinking (teacher readout prompt = our eval prompt
  rendered for Qwen); kept only if argmax(mean) == gold (code/dataset gold); target = soft distribution (d3 recipe, think-gated).
- Programs: after thinking, the teacher writes the facts-only program in format P (grammar enforced via vLLM guided decoding, ≤ 100 tokens);
  execute; keep if G1–G5 + A2 (gold facts where generator/dataset provides them) + A3 (d3 readout with facts → gold, margin 0.2) + A4 placebo
  (≤ 10 % lift on 500-item audit); among accepted, keep the SHORTEST per item (+ one alternative if within +20 % length) — brevity by selection.
- Gemma-thinking programs added for items where Qwen yields none (same filters) — same-family style anchor.
- Injection-labelled families (inj.*) excluded from P-set and from any aux/rationale data (E4).

## 5. Decontamination and quality gates
- Hash-only decontam (SHA-256 of normalised text + MinHash 0.8) against: GSM8K/MATH/MGSM test, AQuA/MathQA test, FinQA/TAT-QA dev+test,
  public JevBench, OD (both parities), dev2, dev3 (both parities), P3 held-out; script outputs counts + dropped NEW ids only.
- Gates: G-T1 teacher accuracy ≥ 95 % on items with gold (first 500, else stop and report); G-T2 program acceptance ≥ 30 % on P-set (first
  1,000, else stop); G-T3 A4 placebo lift ≤ 10 %; G-T4 licence report complete; G-T5 0 decontam hits after dropping.

## 6. Cost, time, stops
- Throughput measured on the first 500 items; projection stop if total > $60 (M1) — M1b conversion is local ($0).
- Instances: g6e.2xlarge × up to 7 (vCPU 56 ≤ 64), each one Qwen vLLM; self-stop watcher (selfstop pattern + spend ledger, 4 h max).
- Estimated: ~110k teacher items × 4 samples × ~900 thinking tokens ≈ 400M tokens is too much → reduce to 2 samples for the relabelled pool
  and D-set, 4 samples only for P-set computation items; re-estimated ≈ 150M tokens; measured throughput decides; cap $60 holds by
  dropping lowest-priority sources first (order: Japanese mirror last-in/first-out, then NuminaMath, then D-set size).

## 7. Outputs feeding later milestones
M2 (d5 stage 1): Qwen soft targets on pool + D-set (≤ 35 % external). M3 (program LoRA): P-set shortest programs (sequence-level KD).
A1–A3 ablations decide CE/aux/epochs for M2.

## 8. rev 2 — fixes for audit rev 1 (supersede §4/§6 where they conflict)
B1 Qwen readout: second SCORING pass per sample — prompt = Qwen chat template + item + the sample's thinking + fixed answer prefix
   ("Answer: "), max_tokens 1, logprobs 20. Each option is mapped to verified single Qwen tokens; case and leading-space variants are summed,
   then renormalised over options. Gate G-T0: mean option mass ≥ 0.95 on the first 500 items, else stop. Teacher target = mean over samples;
   teacher ECE measured and a teacher temperature fitted on pool items with gold BEFORE use (E3); "argmax == gold" drop rate logged per source.
B2 Grammar: vLLM launched with --reasoning-parser qwen3 so guided decoding (format-P grammar) applies only after </think>; fallback = a
   separate non-thinking program call with the grammar. Smoke test on 20 items before scaling (format compliance 100 %, thinking intact).
B3 Cost/time: the $60 cap is binding and enforced by the watcher (Σ instance-hours × price ≤ $60, ledger per boot). No token estimate is
   assumed: a 500-item pilot on ONE instance measures tok/s and mean thinking length; sample counts and the fleet size are then re-planned
   (written into a pilot report) before any fleet launch, dropping lowest-priority sources first (ja mirror → NuminaMath → D-set size).
B4 Conversion artefacts: option positions shuffled with balanced gold position; yes/no 50/50 per source with symmetric threshold offsets;
   score buckets balanced; gate G-T6: an options-only baseline (no question; heuristic + small model) must stay ≤ chance + 5 pp per source,
   else that source's conversion is regenerated once (generator change only, not item selection).
Non-blocking applied: M2 stop rule (held-out non-computation families −1 pp → cut external data); teacher-accuracy claim scoped to our
formats (G-T1 measures converted items); MathQA↔AQuA cross-dedup, AQuA test dropped, MATH-500 dropped, FinQA/ConvFinQA grouped by document;
licence report with CC-BY attribution, MultiHiertt data licence confirmed before use (else excluded), date generator written without ToT
items; decontam hashing by script only, counts out; readout-mass check for score/ja after M2; NuminaMath-TIR filtered by source metadata
(exclude AMC/AIME/olympiad); Gemma-thinking programs tagged for an M3 ablation.
Audit rev 2: PASS. Notes applied: G-T6 — a source still failing after its one regeneration is EXCLUDED; the spend ledger is cumulative
across all boots and relaunches of M1 (one ledger file kept on the Mac side and re-checked before each launch).
- PM 2026-12-04: D-set 23,865 accepted as is; P/D source overlap (11,678) accepted.
- PM 2026-12-04 23:30 JST: M1 cost cap raised (from $60; final figure set from measured throughput, all items, full thinking).
- PM 2026-12-05 00:30 JST: option 2 — overall program cap raised to ~$650; M1 full set (no cuts, K unchanged) on INT4 + prefix reuse + 140-token programs; M1 ledger cap $420. A3/A4 run afterwards on the 12xlarge (Gemma Q4_0 + d3 LoRA).

## 9. rev 3 (2026-12-05 08:30 JST) — G-T1 halt on D-set (AQuA) — diagnosis and gate change (pending audit + PM)
Facts: fleet HALTed 07:05 on 7 AQuA shards (running acc 0.910 vs gold; pool 19,832 items done at 0.977, trunc 0.5 %).
- Converter root cause: num_choice/geo_choice build grid options with decimals_of(gold_str); fraction/percent golds have dec 0 → gold rendered rounded
  (4/13 → "0"). Validator m1b/validate_dset.py (gold option text must parse to gold_value, rel 0.5 %): D 159 (aqua 92, mathqa 67), P 135
  (mathqa 116, dm_units 19); all other sources 0. Fix: build_sets.py rejects a grid when parse(txt[j]) != gold (falls back to native options);
  current run: those ids are dropped from the queue (no rebuild, to keep completed outputs valid).
- Blind adjudication (independent model, Python-computed, labels anonymised) of 80 random non-truncated disagreements: teacher right 55,
  dataset gold right 7, neither 5, ambiguous/broken item 13 → teacher wrong in (7+5)/80 = 15 % of disagreements → ≈ 1.4 pp of AQuA items
  (upper bound ≈ 2.6 pp if all ambiguous count against the teacher); truncation adds ≈ 3 pp (7.2 % × 0.45).
- Truncation: 7.2 % of AQuA items hit max-think 8192 (acc 0.55) vs 0.5 % on pool.
Gate rev (replaces G-T1 for dataset-gold sources; code-gold sources unchanged at 0.95):
 G-T1a per-source running floor after 300 non-converter-bug items: aqua/mathqa 0.88 (measured raw 0.910 with ≈0.8 pp teacher error);
       gsm8k/tatqa/convfinqa/finqa 0.92 (no measurement yet; a halt there triggers the same blind adjudication before any change);
       per-format floor: each of choice/noul/score ≥ source floor − 0.04.
 G-T1b truncation: soft alert > 5 % per source (reported to PM), HALT > 10 %; retry recovery (finish rate, accuracy) reported; truncated items retried once with max-think 14000 (thinking never shortened).
 G-T1c any HALT → blind adjudication of ≥ 60 disagreements; threshold changes only from measured teacher-error rate (< 2 pp of items).
 Training use unchanged: argmax == gold only; per-source drop rate logged; > 15 % reported to PM before M2.
 Resume recomputes running gate stats from saved outputs under the new rules (no stale counters).
Audit rev 3: PASS (2026-12-05). Pending PM sign-off.
