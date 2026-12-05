# M1b licence report (gate G-T4) — 2026-12-04
Only TRAIN splits are used for training. Protected (test/dev) splits were downloaded into raw/protected/ and read only by decontam_m1b.py (hashing).

| Source | Licence | URL | Revision | Attribution | Used |
|---|---|---|---|---|---|
| GSM8K (openai/gsm8k, main/train) | MIT | https://huggingface.co/datasets/openai/gsm8k | 740312add88f781978c0658806c59bc2815b9866 | Cobbe et al. 2021, "Training Verifiers to Solve Math Word Problems" | P, D |
| MathQA (allenai/math_qa, parquet conversion of train) | Apache-2.0 | https://huggingface.co/datasets/allenai/math_qa (data: https://math-qa.github.io/math-QA/) | refs/convert/parquet @ fafb9f7ee5b9ec4da9499f9c4177a4c91389f2d6 (main c4f1cc784c04c4957b50c97858f23893b633eea6) | Amini et al. 2019, "MathQA" | P, D |
| AQuA-RAT (deepmind/aqua_rat, raw/train) | Apache-2.0 | https://huggingface.co/datasets/deepmind/aqua_rat | 33301c6a050c96af81f63cad5562cb5363e88971 | Ling et al. 2017, "Program Induction by Rationale Generation" (DeepMind) | D |
| NuminaMath-TIR (AI-MO/NuminaMath-TIR, train) | Apache-2.0 | https://huggingface.co/datasets/AI-MO/NuminaMath-TIR | 77a91d7b7a1a98ac4b1beb7d86c09d156b935dcd | Project Numina / AI-MO, 2024 | P |
| NuminaMath-CoT (source metadata only, joined on problem text) | Apache-2.0 | https://huggingface.co/datasets/AI-MO/NuminaMath-CoT | 9d8d210c9f6a36c8f3cd84045668c9b7800ef517 | Project Numina / AI-MO, 2024 | metadata only |
| FinQA (czyssrs/FinQA, dataset/train.json) | MIT (GitHub repo); HF card ibm-research/finqa says CC-BY-4.0 — attribute in both cases | https://github.com/czyssrs/FinQA | 0f16e2867befa6840783e58be38c9efb9229d742 | Chen et al. 2021, "FinQA: A Dataset of Numerical Reasoning over Financial Data" | P only (D conversion excluded by G-T6) |
| ConvFinQA (czyssrs/ConvFinQA, data.zip train.json) | MIT | https://github.com/czyssrs/ConvFinQA | cf3eed2d5984960bf06bb8145bcea5e80b0222a6 | Chen et al. 2022, "ConvFinQA" | P, D |
| TAT-QA (next-tat/TAT-QA, tatqa_dataset_train.json) | CC-BY-4.0 | https://huggingface.co/datasets/next-tat/TAT-QA | c96247f5077eac447f63527fd3dcfdc58bb56d6a | Zhu et al. 2021, "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance" (NExT++). CC-BY-4.0: attribution required, changes indicated (items converted to decision formats). | P, D |
| DeepMind mathematics_dataset (generator, pip mathematics_dataset 1.0.1, sympy 1.5.1) | Apache-2.0 | https://github.com/google-deepmind/mathematics_dataset | 427f45075f84b8b9774950196ad63867ca20ffb3 | Saxton et al. 2019, "Analysing Mathematical Reasoning Abilities of Neural Models" | P, D (fresh items) |
| Own date generator (gen_fresh.py) | own | — | this directory | — (written from scratch with datetime; no Test-of-Time items read) | P only (D excluded by G-T6) |

Excluded: **MultiHiertt** — the GitHub repo (psunlpgroup/MultiHiertt @ 45bd9ccdf3142ea059bd5e69c0afb83437fa539c) has an MIT LICENSE for the code, but the data is distributed separately via Google Drive with no stated data licence (tables derived from FinTabNet/company reports). DATA licence not confirmable -> excluded per PLAN_M1 §8.
Protected-only (hashed, never trained): GSM8K test; MATH test (EleutherAI/hendrycks_math 21a5633873b6a120296cce3e2df9d5550074f4a3); MATH-500 (6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be); MGSM (juletxara/mgsm b2f13d426afe3be8d69a7e739b36724db8b66bbc, CC-BY-SA-4.0); AQuA test+val; MathQA test+val; FinQA dev+test; ConvFinQA dev+test; TAT-QA dev+test; JevBench public (github fstandhartinger/jevbench 609a664e81f46e03731600bd7bd9f1b7a61257c5).
Per-item `meta.source` and `meta.license` are set on every output item.
