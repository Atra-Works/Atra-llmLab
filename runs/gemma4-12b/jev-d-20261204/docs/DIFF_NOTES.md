# distill4_ddp.py — differences (line refs: d4 = train/distill4_ddp.py, d2 = train/distill2.py, d7 = runs/jev/d-20261204/distill3_ddp7.py)

## vs distill2.py (recipe source)
1. **Execution**: torchrun DDP (4 ranks), batch-1 forwards, rank r takes `sel[r::4]`, flat SUM all-reduce of grads (d4:197-215) vs single-GPU micro-batches (d2:122-136).
2. **Sampler**: full shuffle, seeded `random.Random(seed)`, identical on all ranks (d4:110-119) vs 512-chunk length buckets with left padding (d2:80-95). Last step completed from a fresh shuffle = same accounting as d2's endless generator (exactly 8 samples/step).
3. **No padding**: batch 1, so no attention_mask / position_ids (d4:172-182 vs d2:98-103). Loss math identical (KL·T², full-vocab CE on gold primary token, −log primary mass).
4. **Hyper-parameters fixed in code** (d4:39-40): lr 5e-5 (d2 default 1e-4; train_d2.sh passed 5e-5), T 1 (d2 default 2.0; train_d2.sh passed 1), accum 8, epochs 1, α .7, β .1, λ .7, γ .5, aux 2/step, stage1 .25, max_rat 2048. CLI overrides removed.
5. **Max length 4,096** for main and aux (d4:39, 62, 73) vs 8,192 (d2:39). Pool: 629 rows dropped -> 15,014 (verified locally with the real Gemma-4 tokenizer).
6. **Data sources**: main = teacher_all (+ optional `--data2` p3) instead of train_cot (d2:54-65). teacher_all has no `teacher_probs`: length check is against `t0` (d4:74-75); d2 fell back to teacher_probs when t0 missing — here such rows are skipped (0 rows in teacher_all).
7. **p3 target** (new, PLAN_UP §8.2 R1): λ·onehot + (1−λ)·t_think if not truncated else t0 (d4:86-91). Optional `--fam-trunc` (§8.3 family rule) OFF by default.
8. **Aux pools** (d4:66-104): stage 1 = train_cot `ext_cot[].text` + teacher_all `cots[].cot` (new); stage 2 = train_cot `qwen_think` + p3 `think_text` only if not truncated and argmax(t_think)==gold (new, d4:92). train_cot aux prompts built from the train_cot row itself (as d2:55-57); id matches with teacher_all are asserted to have identical state/expected (d4:97-105; 4,622 matched, 0 mismatches). p3 think_text is `.strip()`ed like d2 qwen_think.
9. **Aux count across ranks**: rank 0 and rank 1 each run 1 aux, loss γ·la/2 (d4:208-211) — SUM all-reduce equals d2's `γ·la/aux_per_step` twice (d2:134-135). Aux draws from a separate seeded RNG (`seed+1`, d4:163, 200) instead of the global `random.choice`.
10. **Aux CE computed in 256-position chunks under torch.utils.checkpoint** (d4:184-190) instead of one `.float()` over all logits (d2:117-118). Numerically identical (CPU test: loss diff 2e-6, grad diff 0); saves ~4-6 GB on a 2k-target aux.
11. **Gradient checkpointing only for sequences > 1,024 tokens** (d4:167-170, from d7) vs always on (d2:72).
12. **Clip**: same global clip 1.0 but on the all-reduced grads (d4:215); no per-sample clip unless `--fallback`.
13. **Guards** (d4:221-232) replace d2's "mass < 0.5 for 5 steps after step 30" (d2:140-141): NaN/inf (kl, ce, mass, aux, gnorm; checked BEFORE opt.step), KL 50-step mean > 2× steps 1-50 mean after step 300, 50-step mass mean < 0.05 from step 50, 10-step mass mean < 0.05 only for step > 30 (d2's exemption kept). Exit 3 on all ranks.
14. **Logging**: adds aux, gnorm, ps_gnorm_max (and ps_clipped with --fallback); aux logged as mean per-aux CE.
15. **Resume snapshots** every 500 steps (d4:234), `--smoke N`, `--fallback` (new).
16. **LoRA init broadcast** from rank 0 (d4:156).

## vs distill3_ddp7.py (skeleton source)
1. **Objective**: d2 loss (α·KL + (1−α)·CE_fullvocab + β·mass, d4:172-182) vs KL − β·log mass (d7:94-104). Targets: λ-mix with t0 / t_think (d4:64-91) vs jev_targets.build_target + family_gate (d7:47-59); jev_targets not imported.
2. **Aux task added** (d4:184-211); d7 had aux OFF.
3. **Epochs 1** (d4:39) vs 2 (d7:41).
4. **Sampler**: full shuffle (d4:110-119) vs length-bucketed micro-batches (d7:77-112).
5. **Per-sample clip removed** by default; with `--fallback` the d7:116-120 formula `g * clamp(1/(n+1e-6), max=1) / accum` is applied to MAIN samples only (d4:205). Aux grads are never per-sample clipped (d7 had no aux) — flag for review.
6. **LoRA targets**: full TARGET (= distill3_ddp.py / ddp6, d4:22) by default; `--fallback` uses d7's TARGET + exclusion check verbatim (d4:24, 150-154).
7. **Non-finite per-sample grad**: no assert (d7:119 crashed one rank); NaN propagates into the all-reduced stats and triggers the all-rank "ABORT: nan/inf" before the optimizer step (d4:223).
8. **10-step mass guard** fires only for step > 30 (d7: step >= 9), per distill2's exemption.
9. **`--cot` and `--data2` args**, `--smoke`, `D4_DEVICE=cpu` (gloo; local test harness only) (d4:27-37, 129-132).
10. **Log** adds ce, aux, stage; ps_clipped only with --fallback.
11. **Grad accumulation**: each backward unit is flattened immediately into `flat` (as d7) in both modes; d7's `.targets.json` dump removed.
