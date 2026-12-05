# M1b report — local conversion, $0 (2026-12-04)
Pipeline (run in order, venv `.venv`, python -I): load_sources.py -> gen_fresh.py -> dedup.py -> decontam_m1b.py -> build_sets.py (+gate_t6.py) -> check_prompt.py.
Counts JSON: interm/{load_counts,fresh_counts,dedup_counts,decontam_summary,build_summary,prompt_check}.json.

## Counts per source and stage
| Source | loaded (train, numeric gold) | after dedup | after decontam | P-set | D-set |
|---|---|---|---|---|---|
| gsm8k | 7,473 | 7,471 | 7,468 | 6,500 | 4,000 |
| mathqa | 28,995 | 10,016 | 5,500 | 4,500 | 5,465 |
| aqua | 97,467 | 27,597 | 24,520 | – | 6,500 |
| numina_tir (cn_k12/gsm8k/synthetic_math only) | 29,995 | 25,445 | 25,425 | 8,000 | – |
| finqa | 5,353 | 4,820 | 4,623 | 1,800 | 0 (G-T6 excl.) |
| convfinqa (last turn + history) | 3,012 | 2,563 | 2,525 | 1,000 | 2,500 |
| tatqa (arithmetic+count) | 5,857 | 5,778 | 5,584 | 1,700 | 4,000 |
| dm_arith / dm_units / dm_time / dm_prob / dm_compare | 2,100 / 2,600 / 1,800 / 1,800 / 1,900 | ≈same | 1,238 / 2,600 / 1,800 / 1,800 / 1,900 | 600/600/400/600/– | 500 / 0 / 0 / 0 / 900 |
| own_dates | 3,600 | 3,598 | 3,598 | 1,300 | 0 (G-T6 excl.) |
| **Total** | | 97,487 | 88,581 | **27,000** (+3,000 ja slot) | **23,865** (+4,000 ja slot) |

NuminaMath-TIR drops by source: olympiads 26,511, math 9,231, amc_aime 3,112, aops_forum 1,877, orca_math 1,692 (Orca excluded by plan).
Dedup: exact SHA on NFKC/lower/punct-stripped text, numbers masked for external sources (generated ones keep numbers); MinHash 13-gram 0.8.
AQuA has massive internal template duplication (68,889 exact drops); MathQA↔AQuA cross: MathQA kept, 243 AQuA MinHash drops plus masked-SHA drops (not tallied separately).
D-set by bucket: word_problems 10,000, table_finance 6,500 (target 10k), multiple_choice 5,962, units_thresholds 1,400, probability 3, dates_time 0
(target 36k en). The shortfall is because G-T6 excluded the dates/units/probability generators and FinQA. D types: choice 12,328 / yes-no 5,871 / score 5,666. Gold position, yes/no and score band are balanced per source by cycling.
P∩D item overlap: 11,678 source items appear in both sets, each with its own conversion.

## G-T4 licences: PASS
See LICENSES.md for licence, URL, revision and attribution. **MultiHiertt is EXCLUDED**: the repo's MIT licence covers the code, while the data is on Google Drive with no stated data licence.

## G-T5 decontam (hash-only): PASS
Protected set sizes: GSM8K test 1,319; MATH test 5,000; MATH-500 500; MGSM 2,750; AQuA test+val 508; MathQA test+val 7,460; FinQA dev+test 2,030; ConvFinQA dev+test 2,470; TAT-QA dev+test 4,970;
JevBench public 231 (fresh clone, because /private/tmp had been cleared); our eval files 10,710 items from 32 files (all 7 named files found); 1,230 protected document ids.
Dropped 8,906 items (ids are in decontam_summary.json). Rule hits: mathqa hash 3,253 / shingle 3,676 / minhash 302; aqua 1,144 / 3,045 / 1,095; dm_arith hash 861 (number-masked hash, conservative);
tatqa 161/80/120; finqa 100/130/18; convfinqa shingle 38; numina 7/13; gsm8k shingle 3; doc-id 0. The re-scan of the kept set gives **0 hits**.
Incident: one schema-inspection command globbed raw/** and printed a single row from several protected parquet files (GSM8K/MathQA/AQuA test, MATH test, MGSM). No data or generator was changed in response.

## G-T6 options-only baseline (≤ chance + 5 pp for every type)
Round 0 (all sources) fails: dm_prob choice 28.3/22.5; dm_time score 25.4/20.3; dm_units choice 28.1/22.6; finqa score 26.3/20.2; gsm8k score 25.4/20.3; own_dates score 26.9/20.1.
Round 1, the one regeneration (generator change only: geometric distractors at the gold's own rounding quantum, geometric score bands, wider yes/no offsets):
gsm8k PASSES (choice 24.6/22.5, score 22.9/20.0). Still failing: dm_prob choice 28.1/22.4; dm_time score 28.5/20.1; dm_units choice 30.8/22.6; finqa score 26.2/20.1; own_dates score 25.6/20.1. **These are EXCLUDED from the D-set.**
In P they stay with `meta.decision_usable=false`, because programs need only the gold.
Cause: the numeric gold has a narrow prior per source, so band edges and option magnitudes alone reveal the answer.
Passing sources in the final D-set (best/chance): aqua, mathqa, convfinqa, tatqa, dm_arith, dm_compare, gsm8k (round 1). All are within +5 pp.
Note: an earlier run's "round 1" did not change the score generator (a bug), so I discarded it and reran. The round 0 generators are byte-identical and seeded.

## Prompt check: PASS
train/prompt.py renders 20 items per source for P and D with the Gemma-4 tokenizer, and every readout id is a single token.
Mean prompt length is 90–160 tokens for word problems and 750–1,160 for finance (max 1,745).
