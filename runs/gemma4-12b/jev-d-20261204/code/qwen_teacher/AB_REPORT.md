# Teacher A/B vs Qwen3.8-27B-FP8 (pilot box, 1x L40S, 2026-12-04)

Same 100 pilot item ids (`pilot_out/ab_ids.txt`). Prompts, K=4, the template's default effort (xhigh), thinking budget and readout are identical to FP8. Programs were scored on G1–G2 + A1/A2; A3 is deferred.
INT4 finished 97/100 items and Bonsai 98/100 before the time cut (in-flight stragglers were killed). All metrics use the common items.

| model | n | top-answer agree | acc (ref → model) | Δacc pp | mean abs dp | KL(ref‖model) | mass | think tok (ref → model) | program acc (ref → model) | gen tok/s | items/h | max running | max KV % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int4 | 97 | 100.0% | 99.0% → 99.0% | +0.0 | 0.0026 | 0.0037 | 0.9998 | 348 → 342 | 13% → 11% (n=79) | 197.5 | 520.2 | 96 | 99.8 |
| bonsai_q2 | 98 | 99.0% | 99.0% → 98.0% | -1.0 | 0.0084 | 0.2151 | 0.8416 | 351 → 381 | 13% → 14% (n=79) | 106.7 | 248.6 | ? | ? |

The FP8 reference was scored with the fixed label readout. For the FP8 rows, gen tok/s and items/h are the pilot's 131 tok/s / ~300 items/h, measured with vLLM at max-num-seqs 128 and bf16 KV.

## Throughput and memory (server side)
- **FP8 (vLLM 0.34):** weights take 28.8 GiB. The KV cache held 84k tokens (bf16) or 191k tokens (fp8 KV at 8 GiB). Running sequences peaked at 22, then 36, with KV at 95–100 %. 10 GiB of KV caused an OOM in a linear-attention prefill.
- **INT4 (RedHatAI W4A16, compressed-tensors, vLLM 0.34):** weights take 17.6 GiB and the KV cache holds 477k tokens. Running sequences peaked at 96 with KV at 99.8 %. It completed 520 items/h at K=4, 1.7× FP8.
- **Bonsai Q2_0 (llama.cpp 9cc2807, 64 slots, unified KV q8_0, 400k ctx):** 64 slots were busy. Each slot decoded at about 2.9 tok/s, about 165 tok/s in aggregate. It completed 249 items/h, slower than FP8 per GPU-h.
- On every server the bottleneck is KV capacity plus re-prefill. With prefix caching off, the scoring and program passes re-prefill prompt+thinking. With prefix caching on, mamba 'align' mode limits concurrency to about 22 sequences.
- **Next lever (not yet measured):** let the program pass share the scoring prefix, and test prefix caching on INT4.

## Recommendation per use
- **(i) Decision teacher: INT4.** It matches FP8 within noise: top answer agrees on 100 %, accuracy is unchanged (+0.0 pp), mean |Δp| is 0.003, KL is 0.004, and mass is 0.9998. It runs at 1.7× the throughput. Bonsai is rejected: mass 0.84 fails G-T0 and KL is 0.22, even though argmax agreement is 99 %.
- **(ii) Program candidates: INT4, or FP8 when budget allows.** INT4's acceptance (11 % vs 13 %, n=79) is within noise. Both are far below the 30 % G-T2 gate, so the program step must be fixed first (100-token truncation, A3 deferred). Bonsai shows similar acceptance but slower throughput, so it is not recommended.
- **(iii) Translation: INT4.** Translation was not measured in the A/B. It is non-thinking and JSON-guided, and INT4's output distribution matches FP8 closely. Bonsai's low label mass suggests it follows formats less reliably.

**Cost:** the full input set (no cuts) needs about 142 INT4 instance-h, $355–425, versus about 214 FP8 instance-h, $535–642. Both are above the $200 cap, so more speed is needed (prefix sharing), or the PM must decide.
