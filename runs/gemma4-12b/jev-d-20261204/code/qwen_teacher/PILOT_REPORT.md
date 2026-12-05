# M1 pilot report (Qwen3.8-27B-FP8 teacher, 1x g6e.2xlarge)

Source: `pilot.jsonl` — 205 items, K=4 thinking samples/item, 820 samples, effort=template default (xhigh).

## Throughput

- wall time (cumulative over resumes): 0.12 h; generated tokens: 14,337
- aggregate generation rate: **131 tok/s** per instance
- mean thinking length: **396 tokens** (median 298; truncated 1/820)
- mean program tokens per program sample: 50.6; fallback used: 41/628; grammar ok 530/530, over 100 tok 98
- items/hour at K=4: 1,669

## Gates

| gate | value | pass |
|---|---|---|
| G-T0 mean option mass >= 0.95 | 0.9999 | PASS |
| G-T1 accuracy on gold >= 95 % | 98.049% (n=205) | PASS |
| G-T2 early program acceptance >= 30 % (A1+A2, A3 deferred) | 14.0% (22/157) | FAIL |

## Teacher calibration (sample-mean probabilities, items with gold)

- n=205; ECE 0.0141; NLL 0.1835
- fitted temperature **T = 2.20** (NLL 0.1242, ECE after T 0.0384)

argmax≠gold drop rate per source:

| source | items with gold | dropped | rate |
|---|---|---|---|
| p3_all | 53 | 0 | 0.0% |
| teacher_all | 152 | 4 | 2.6% |

## Re-plan under the cap

Ledger: cap $200.00, spent $7.98 (incl. reservations of open boots), **remaining $192.02**. Set sizes (items): pool=19,832, dset=23,865, pset=33,848, ja=5,086.
Per item-sample tokens: think 396 + 1 scoring; P-set adds 51 program tokens. Rate 131 tok/s/instance (measured). Wall time per instance capped at 3.0 h by the watcher.

| samples (pool, D, P) | M tokens | GPU-h | cost @$2.5/h | cost @$3.0/h | instances for ≤ 3.0 h wall | fits remaining @$3.0 |
|---|---|---|---|---|---|---|
| 2, 2, 4 | 101 | 213.8 | $535 | $642 | 72 (> 7: vCPU quota) | NO |
| 4, 4, 4 | 136 | 287.5 | $719 | $862 | 96 (> 7: vCPU quota) | NO |
| 1, 1, 2 | 53 | 112.7 | $282 | $338 | 38 (> 7: vCPU quota) | NO |

### FULL input set (no cuts; K 2/2/4 + ja) at the measured rate

| instances | wall h | instance-h | $ @2.5 | $ @3.0 |
|---|---|---|---|---|
| 1 | 213.8 | 213.8 | $535 | $642 |
| 2 | 106.9 | 213.8 | $535 | $642 |
| 3 | 71.3 | 213.8 | $535 | $642 |
| 4 | 53.5 | 213.8 | $535 | $642 |
| 5 | 42.8 | 213.8 | $535 | $642 |
| 6 | 35.6 | 213.8 | $535 | $642 |
| 7 | 30.5 | 213.8 | $535 | $642 |

Cost per 1,000 item-samples: 0.84 GPU-h = $2.11 @$2.5, $2.53 @$3.0. Drop order if nothing fits: ja mirror → NuminaMath → D-set size (§6).

A4 placebo and A3 (Gemma d3 readout) are pending: `teacher.py a3 --placebo 500` on a box serving the d3 LoRA.

## Same projection at the INT4 rate (197.5 tok/s/instance, 520 items/h at K=4; see AB_REPORT.md)

| instances | wall h | instance-h | $ @2.5 | $ @3.0 |
|---|---|---|---|---|
| 1 | 141.8 | 141.8 | $355 | $425 |
| 2 | 70.9 | 141.8 | $355 | $425 |
| 3 | 47.3 | 141.8 | $355 | $425 |
| 4 | 35.5 | 141.8 | $355 | $425 |
| 5 | 28.4 | 141.8 | $355 | $425 |
| 6 | 23.6 | 141.8 | $355 | $425 |
| 7 | 20.3 | 141.8 | $355 | $425 |


Rate notes: FP8 rate = the pilot's measured 131 tok/s (~300 items/h). Concurrency fixes tried on FP8: fp8 KV + no prefix cache + 0.95 util lifted running seqs 22→36 and peak decode 150→500 tok/s, but the server became prefill-bound (scoring + program passes re-prefill prompt+thinking without prefix cache; 2–4k prompt tok/s vs 40–500 gen tok/s) and no clean 100-item FP8 measurement finished in budget.

## Options A (shared program prefix) + C (program cap 140), INT4, 1x g6e.2xlarge (2026-12-05)
- Throughput, 100 pilot items each, K=4, shared program prefix:
  - prefix caching ON (mamba 'align'): **459 items/h** (785 s per 100 items);
  - prefix caching OFF: 332 items/h.
  ON is the default (`PREFIX_CACHE=1`). Hit rate was only ~20 %, because hybrid-model caching is block-aligned.
- 50 P-set items end-to-end (200 program samples), A3/A4 deferred because there is no Gemma Q4_0 gguf on this box:
  - truncation at 140 tokens: 9.5 % (19/200); grammar violations: 0;
  - G1 181/200, A1 63/200;
  - acceptance without A3: items 16/50 = 32 %, samples 48/200 = 24 %;
  - median program length: 78 tokens (G1-valid), 67.5 tokens (selected shortest).
- Full input set (no cuts, K 2/2/4 + ja ≈ 236.5k samples) at 1,836 samples/h (approximate: program and decision samples treated as equal cost):
  **129 instance-h, $322 @2.5 / $386 @3.0**. Wall time is 129 h on 1 instance, 43 h on 3, and 18.4 h on 7.
