"""distill4_ddp (d4, PLAN_UP §3 P2 + §8.2 R1 + §9): the distill2 (d2) recipe -- soft-target answer distillation + native-thought-channel
rationale AUX -- run data-parallel with the distill3_ddp7 skeleton (batch-1 forwards, rank-strided samples, flat SUM all-reduce of grads,
guards, resume snapshots). Launch: torchrun --nproc_per_node 4 (run: 4x L40S).
Main samples: --data teacher_all.jsonl (prompt > 4,096 tok dropped -> 15,014) and optional --data2 teacher_think_p3.py records.
  target = lam*onehot(gold) + (1-lam)*t,  t = t0 (pool; p3 if truncated) or t_think (p3, not truncated); lam 0.7.
  loss   = alpha*T^2*KL(t_T || s_T) + (1-alpha)*CE_fullvocab(gold primary token) + beta*(-log primary mass); alpha 0.7, T 1, beta 0.1.
AUX (gamma 0.5): eval prompt with the thought channel filled by a rationale, then '<channel|>' + gold option token; CE on those tokens.
  2 aux sequences per optimizer step GLOBAL (rank 0 and rank 1 one each, loss gamma*la/2 -> SUM all-reduce == distill2 scaling).
  stage 1 (first 25 % of steps): train_cot ext_cot[].text + teacher_all cots[].cot; stage 2: train_cot qwen_think + p3 think_text
  (only not truncated and argmax(t_think) == gold). Rationale capped at 2,048 tokens; aux sequences > 4,096 tokens skipped.
Optimizer: AdamW 5e-5 wd 0, cosine with 3 % warmup, 1 epoch, 8 main samples/step (2 per rank x 4), global clip 1.0 only.
LoRA r16 a32 dropout 0.05 on all q/k/v/o/gate/up/down. --fallback (second launch only): run-6 per-sample clip + run-7 LoRA exclusion.
--smoke N: rank 0 gets the longest main item and the longest aux item in step 1; exits after N steps without saving.
usage: torchrun --nproc_per_node 4 distill4_ddp.py --data teacher_all.jsonl --cot train_cot.jsonl [--data2 p3.jsonl] --base B --out O
"""
from __future__ import annotations
import argparse, collections, importlib.util, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("d1prompt", os.environ.get("D1_PROMPT", os.path.join(HERE, "prompt.py")))
P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
TARGET = r".*language_model.*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"  # distill2 / distill3_ddp
# --fallback only: run 7 (PLAN_V5 §1d) exclusion, verbatim from distill3_ddp7.py:24
TARGET_RUN7 = r".*language_model.*layers\.(?!(?:11\.self_attn\.(?:k_proj|o_proj)|0\.self_attn\.o_proj|2\.self_attn\.o_proj)$)\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="teacher_all.jsonl (existing pool)")
    ap.add_argument("--data2", default=None, help="teacher_think_p3.py records (new items), optional")
    ap.add_argument("--cot", required=True, help="phase1b train_cot.jsonl (ext_cot / qwen_think rationales)")
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fallback", action="store_true", help="second launch only: run-6 per-sample clip C=1.0 + run-7 LoRA exclusion")
    ap.add_argument("--smoke", type=int, default=0, help="run N steps (longest main + longest aux on rank 0 first), exit without saving")
    ap.add_argument("--fam-trunc", type=float, default=0.4, help="PLAN_UP §8.3 rule (ON, 0.4): p3 families with truncation share > x use t0, no aux")
    a = ap.parse_args(argv)
    # fixed recipe (PLAN_UP §3 P2 table, PM-approved §9); no overrides
    a.lr, a.epochs, a.accum, a.r, a.max_len, a.T = 5e-5, 1, 8, 16, 4096, 1.0
    a.alpha, a.beta, a.lam, a.gamma, a.aux_per_step, a.stage1_frac, a.max_rat = 0.7, 0.1, 0.7, 0.5, 2, 0.25, 2048
    return a


def _prompt(tok, r):
    qq = P.as_question(r["question"])
    user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return prompt, [g[0] for g in P.readout_ids(tok, qq)]


def _argmax(x): return max(range(len(x)), key=x.__getitem__)


def build_data(tok, a, log=print):
    """pure python (no torch): returns data [(ids, prim, target, gold)], aux1, aux2 [(ids, s0)], stats"""
    ENC = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    close = ENC("<channel|>"); st = collections.Counter()
    def aux_ex(prompt, rat, gold_tok):  # distill2.py:47-53, max_len 8192 -> 4096
        rid = ENC(rat)[: a.max_rat]
        assert prompt.endswith("<channel|>"); pi = ENC(prompt[: -len("<channel|>")])
        fi = pi + rid + close + [gold_tok]
        if len(fi) > a.max_len: st["aux_too_long"] += 1; return None
        return (fi, len(pi))
    def mix(t, gold):  # distill2.py:64
        return [a.lam * (k == gold) + (1 - a.lam) * p for k, p in enumerate(t)]
    data, aux1, aux2 = [], [], []
    pool = [json.loads(l) for l in open(a.data)]; pool_ids = {}
    for r in pool:
        if "error" in r: st["pool_error"] += 1; continue
        prompt, prim = _prompt(tok, r); ids = ENC(prompt); g = int(r["gold"]); pool_ids[r["id"]] = r
        for c in r.get("cots") or []:  # stage-1 aux (teacher_all `cots`, key `cot`); built from this row's own prompt
            x = aux_ex(prompt, c["cot"], prim[g]); x and aux1.append(x); st["aux1_cots"] += bool(x)
        if len(ids) > a.max_len: st["pool_too_long"] += 1; continue
        t0 = r.get("t0")
        if not t0 or len(t0) != len(prim): st["pool_bad_t0"] += 1; continue
        data.append((ids, prim, mix(t0, g), g)); st["pool_main"] += 1
    if a.data2:
        p3 = [json.loads(l) for l in open(a.data2)]
        fam_n, fam_tr = collections.Counter(), collections.Counter()
        for r in p3:
            if "error" not in r and r.get("t_think"): fam_n[r.get("template")] += 1; fam_tr[r.get("template")] += bool(r.get("truncated"))
        fam_bad = {f for f in fam_n if a.fam_trunc > 0 and fam_tr[f] / fam_n[f] > a.fam_trunc}
        st["p3_fam_trunc_blocked"] = len(fam_bad)
        for r in p3:
            if "error" in r or not r.get("t_think") or not r.get("t0"): st["p3_error"] += 1; continue
            if r["id"] in pool_ids: st["p3_id_in_pool"] += 1  # reported only (new items are expected to be disjoint)
            prompt, prim = _prompt(tok, r); ids = ENC(prompt); g = int(r["gold"])
            if len(ids) > a.max_len: st["p3_too_long"] += 1; continue
            if len(r["t0"]) != len(prim) or len(r["t_think"]) != len(prim): st["p3_bad_len"] += 1; continue
            use_think = not r.get("truncated") and r.get("template") not in fam_bad
            data.append((ids, prim, mix(r["t_think"] if use_think else r["t0"], g), g)); st["p3_main"] += 1; st["p3_target_think"] += use_think
            if use_think and _argmax(r["t_think"]) == g and r.get("think_text"):  # PLAN_UP §8.2 R1 rationale gate
                x = aux_ex(prompt, r["think_text"].strip(), prim[g]); x and aux2.append(x); st["aux2_p3"] += bool(x)
    for r in (json.loads(l) for l in open(a.cot)):  # train_cot: prompt built from the train_cot row itself (distill2.py:54-70)
        prompt, prim = _prompt(tok, r); g = int(r["gold"])
        if not 0 <= g < len(prim): st["cot_bad_gold"] += 1; continue
        m = pool_ids.get(r["id"])
        if m is not None:  # id match must also be a state/answer match (else the rationale would be paired with another item)
            if m["state"] != r["state"] or str(m["expected"]) != str(r["expected"]): st["cot_id_state_mismatch"] += 1
            else: st["cot_id_matched"] += 1
        for e in r.get("ext_cot") or []:
            x = aux_ex(prompt, e["text"], prim[g]); x and aux1.append(x); st["aux1_ext"] += bool(x)
        if r.get("qwen_think"):
            x = aux_ex(prompt, r["qwen_think"].strip(), prim[g]); x and aux2.append(x); st["aux2_qwen"] += bool(x)
    assert st["cot_id_state_mismatch"] == 0, "train_cot id matches a teacher_all id with different state/expected"
    log(f"examples {len(data)} aux_stage1 {len(aux1)} aux_stage2 {len(aux2)} {dict(st)}", flush=True)
    return data, aux1, aux2, st


def main_order(n, steps, accum, seed, smoke_first=None):
    """full shuffle (no length buckets), identical on all ranks; distill2 accounting: exactly accum samples per step, the last step
    is completed from a fresh shuffle (distill2's generator loops forever)."""
    rng = random.Random(seed); order = []
    while len(order) < steps * accum:
        idx = list(range(n)); rng.shuffle(idx); order += idx
    order = order[: steps * accum]
    if smoke_first is not None:  # smoke: longest main item -> slot 0 (rank 0, step 1)
        j = order.index(smoke_first); order[0], order[j] = order[j], order[0]
    return order


def main():
    import torch
    import torch.distributed as dist
    import torch.utils.checkpoint
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    a = get_args()
    DEV = os.environ.get("D4_DEVICE", "cuda")  # "cpu" only for the local gloo test harness; training always runs on cuda/nccl
    dist.init_process_group("nccl" if DEV == "cuda" else "gloo"); RK, WS = dist.get_rank(), dist.get_world_size(); LR_ = int(os.environ["LOCAL_RANK"])
    if DEV == "cuda": torch.cuda.set_device(LR_)
    peak = lambda: torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0.0
    assert a.accum % WS == 0 and WS >= a.aux_per_step
    random.seed(a.seed); torch.manual_seed(a.seed)
    if RK: import builtins; builtins.print = lambda *x, **k: None
    tok = AutoTokenizer.from_pretrained(a.base)
    data, aux1, aux2, _ = build_data(tok, a, log=print)  # print is silenced on RK > 0
    steps = math.ceil(len(data) * a.epochs / a.accum); warm = max(1, int(0.03 * steps)); s1_end = a.stage1_frac * steps
    print(f"steps {steps} warmup {warm} stage1 steps {math.ceil(s1_end)} fallback {a.fallback} smoke {a.smoke}", flush=True)

    def load_model(base):
        try:
            from transformers import AutoModelForImageTextToText as M
            return M.from_pretrained(base, dtype=torch.bfloat16, device_map={"": LR_ if DEV == "cuda" else "cpu"}, low_cpu_mem_usage=True)
        except Exception as e:
            print("fallback CausalLM:", repr(e)[:160]); from transformers import AutoModelForCausalLM as M
            return M.from_pretrained(base, dtype=torch.bfloat16, device_map={"": LR_ if DEV == "cuda" else "cpu"}, low_cpu_mem_usage=True)
    model = load_model(a.base); model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=TARGET_RUN7 if a.fallback else TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if a.fallback:  # verbatim from distill3_ddp7.py:66-69
        _ex = [n for n, _ in model.named_modules() if n.endswith(("layers.11.self_attn.k_proj", "layers.11.self_attn.o_proj", "layers.0.self_attn.o_proj", "layers.2.self_attn.o_proj")) and "language_model" in n]
        _bad = [n for n in _ex if any(k.startswith(n + ".lora_") for k, _ in model.named_parameters())]
        _nl = sum(1 for n, _ in model.named_parameters() if "lora_A" in n)
        print(f"run7 exclusion check: excluded={len(_ex)} still_lora={_bad} lora_modules={_nl}", flush=True); assert len(_ex) == 4 and not _bad
    for p_ in [p for p in model.parameters() if p.requires_grad]: dist.broadcast(p_.data, 0)  # identical LoRA init on all ranks
    params = [p for p in model.parameters() if p.requires_grad]; NP = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    longest = max(range(len(data)), key=lambda i: len(data[i][0])) if a.smoke else None
    order = main_order(len(data), steps, a.accum, a.seed, longest)
    arng = random.Random(a.seed + 1)  # aux draws: same stream on all ranks, rank k (< aux_per_step) uses draw k
    smoke_aux = sorted(aux1 + aux2, key=lambda x: -len(x[0]))[: a.aux_per_step] if a.smoke else None
    base = model.get_base_model(); gc_state = [True]

    def set_ckpt(n):  # distill3_ddp7: recompute only for sequences > 1,024 tokens
        want = n > 1024
        if want != gc_state[0]:
            (base.gradient_checkpointing_enable if want else base.gradient_checkpointing_disable)(); gc_state[0] = want

    def run_main(i):  # distill2 run_mb at batch size 1 (no padding -> no attention mask / position ids needed)
        ids, prim, tp, gold = data[i]; set_ckpt(len(ids))
        lg = model(input_ids=torch.tensor([ids], device=DEV), logits_to_keep=1).logits[0, -1].float()
        full_lp = torch.log_softmax(lg, -1); opt_logits = lg[prim]
        s_lp_T = torch.log_softmax(opt_logits / a.T, -1)
        t = torch.tensor(tp, device=DEV).clamp_min(1e-8); t_T = torch.softmax(torch.log(t) / a.T, -1)
        kl = (t_T * (torch.log(t_T) - s_lp_T)).sum() * a.T ** 2
        ce = -full_lp[prim[gold]]
        mass_pen = -torch.logsumexp(full_lp[prim], -1)
        loss = a.alpha * kl + (1 - a.alpha) * ce + a.beta * mass_pen
        return loss, [kl.item(), ce.item(), math.exp(-mass_pen.item()), float(opt_logits.argmax().item() == gold)]

    # aux head without full logits (OOM fix, run d4 step 362): the HF wrapper forward (Gemma4UnifiedForConditionalGeneration /
    # ...ForCausalLM.forward) is inner model -> last_hidden_state -> slice to logits_to_keep -> lm_head -> softcap (x/cap, tanh, *cap).
    # PEFT injects LoRA in place, so base.model(...) runs the LoRA layers; lm_head is not a LoRA target (frozen).
    inner, lm_head = base.model, base.lm_head
    cap = (base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config).final_logit_softcapping

    def _ce_chunk(h, y):  # one chunk: lm_head + softcap exactly as HF (bf16), CE-sum in fp32; recomputed in backward (checkpoint)
        l = lm_head(h)
        if cap is not None: l = torch.tanh(l / cap) * cap
        return torch.nn.functional.cross_entropy(l.float(), y, reduction="sum")

    def run_aux(ex):  # distill2 run_aux; logits only ever exist for one 64-position chunk at a time
        ids, s0 = ex; set_ckpt(len(ids)); x = torch.tensor([ids], device=DEV); n = len(ids) - s0
        h = inner(input_ids=x, logits_to_keep=n + 1, return_dict=True).last_hidden_state
        if h.shape[1] == len(ids): h = h[:, -(n + 1):]  # as the wrapper: inner may already have sliced to logits_to_keep
        h = h[0, :-1]; y = x[0, s0:]
        tot = sum(torch.utils.checkpoint.checkpoint(_ce_chunk, h[c:c + 64], y[c:c + 64], use_reentrant=False) for c in range(0, n, 64))
        return tot / n

    def flat_grad():
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params]); opt.zero_grad(set_to_none=True); return g

    t0 = time.time(); log = open(a.out + ".log.jsonl", "a") if RK == 0 else None; model.train(); hist = []; base_kl = [float("inf")]
    n_steps = min(steps, a.smoke) if a.smoke else steps
    for step in range(n_steps):
        sel = order[step * a.accum:(step + 1) * a.accum]; s1 = step < s1_end and bool(aux1)
        pool = (aux1 if s1 else aux2) or aux1
        draws = [arng.randrange(len(pool)) for _ in range(a.aux_per_step)] if pool else []
        # st: kl, ce, mass, acc, n_main, aux_sum, n_aux, ps_clipped
        st = torch.zeros(8, device=DEV); mx = torch.zeros(1, device=DEV); flat = torch.zeros(NP, device=DEV)
        # speed (PLAN_UP §11): LPT load balancing of the step's 8 main + 2 aux jobs over ranks (deterministic, identical on all ranks;
        # cost ~ tokens, x1.33 with recompute > 1,024, aux x1.6 for the full-sequence logits). Sum of gradients unchanged.
        cost = lambda L, aux: L * (1.33 if L > 1024 else 1.0) * (1.6 if aux else 1.0)
        auxex = [(smoke_aux[k] if (a.smoke and step == 0) else pool[d]) for k, d in enumerate(draws)]
        jobs = [(cost(len(data[i][0]), False), 0, j, i) for j, i in enumerate(sel)] + [(cost(len(e[0]), True), 1, k, k) for k, e in enumerate(auxex)]
        load = [0.0] * WS; mine_m, mine_a = [], []
        for c_, typ, j, ref in sorted(jobs, key=lambda z: (-z[0], z[1], z[2])):
            r = min(range(WS), key=lambda q: (load[q], q)); load[r] += c_
            if r == RK: (mine_a if typ else mine_m).append(ref)
        for i in mine_m:
            loss, m = run_main(i); loss.backward(); g = flat_grad(); n = g.norm()
            c = (torch.clamp(1.0 / (n + 1e-6), max=1.0) if a.fallback else 1.0) / a.accum  # --fallback: run-6 per-sample clip (ddp7:116-120)
            flat += g * c; st += torch.tensor(m + [1.0, 0.0, 0.0, float(a.fallback and n.item() > 1.0)], device=DEV)
            mx = torch.maximum(mx, n.reshape(1))
            del loss, g; torch.cuda.empty_cache()  # OOM fix
        for k in mine_a:
            la = run_aux(auxex[k]); (a.gamma * la / a.aux_per_step).backward(); flat += flat_grad(); torch.cuda.empty_cache()  # OOM fix (fragmentation after LPT mixing)
            st[5] += la.item(); st[6] += 1
        dist.all_reduce(flat); dist.all_reduce(st); dist.all_reduce(mx, op=dist.ReduceOp.MAX); o = 0
        for p in params:
            k = p.numel(); p.grad = flat[o:o + k].view_as(p).to(p.dtype); o += k
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()  # identical on all ranks (grads identical after all-reduce)
        seen = int(st[4].item()); tot = dict(zip(["kl", "ce", "mass", "acc"], st[:4].tolist())); aux = st[5].item() / max(1.0, st[6].item())
        rec = {"step": step + 1, "of": steps, "samples": seen, **{k: round(v / seen, 4) for k, v in tot.items()}, "aux": round(aux, 4),
               "stage": 1 if s1 else 2, "lr": sched.get_last_lr()[0], "s": round(time.time() - t0),
               "peak_gb": round(peak(), 1), "gnorm": round(gn, 4), "ps_gnorm_max": round(mx.item(), 2)}
        if a.fallback: rec["ps_clipped"] = int(st[7].item())
        # guards (all inputs all-reduced -> same decision on every rank): NaN/inf before the optimizer step; KL divergence after step 300;
        # mass collapse (50-step mean < 0.05 from step 50; 10-step mean < 0.05 only for step > 30 = distill2's step <= 30 exemption)
        why = "nan/inf" if not all(math.isfinite(v) for v in (rec["kl"], rec["ce"], rec["mass"], aux, gn)) else None
        if not why:
            opt.step(); sched.step(); rec["lr"] = sched.get_last_lr()[0]
            hist.append((rec["kl"], rec["mass"])); w = hist[-50:]; mk = sum(x[0] for x in w) / len(w); mm = sum(x[1] for x in w) / len(w)
            if step == 49: base_kl[0] = mk
            why = ("kl diverged" if step >= 300 and mk > 2 * base_kl[0] else "mass collapse" if step >= 49 and mm < 0.05
                   else "mass collapse (10-step)" if step > 30 and sum(x[1] for x in hist[-10:]) / 10 < 0.05 else None)
        opt.zero_grad(set_to_none=True)
        if RK == 0: log.write(json.dumps(rec) + "\n"); log.flush()
        if why: print("ABORT:", why, rec, flush=True); dist.destroy_process_group(); sys.exit(3)
        if (step + 1) % 10 == 0 or step < 3 or a.smoke: print(rec, flush=True)
        if RK == 0 and not a.smoke and (step + 1) % 500 == 0: model.save_pretrained(a.out + f"/resume-{step + 1}")  # crash-resume only
    if a.smoke:
        pk = torch.tensor([peak()], device=DEV); dist.all_reduce(pk, op=dist.ReduceOp.MAX)
        print(f"SMOKE DONE {n_steps} steps; max peak over ranks {pk.item():.1f} GB (not saved)", flush=True)
        dist.barrier(); dist.destroy_process_group(); return
    if RK == 0: model.save_pretrained(a.out); tok.save_pretrained(a.out); print("SAVED", a.out, flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
