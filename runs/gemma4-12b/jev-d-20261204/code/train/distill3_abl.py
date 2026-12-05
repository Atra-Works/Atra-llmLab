"""distill3_abl: distill3_ddp7.py (run 7 = d3) + three OFF-by-default single-factor ablation flags. With no flags the computation is
identical to distill3_ddp7.py (same data, order, RNG streams, loss, clip, optimizer, logs).
  --ce W      loss = (1-W)*KL + W*CE_fullvocab(gold primary token) + beta*(-log mass)   (distill4_ddp run_main form, alpha = 1-W)
  --aux       + distill2/d4 aux rationale CE (gamma 0.5, 2 aux sequences per step GLOBAL, loss gamma*la/2), chunked lm_head CE from
              last_hidden_state; pools: stage 1 (first 25 % of steps) train_cot ext_cot + teacher_all cots, stage 2 train_cot qwen_think +
              optional --data2 p3 think_text (not truncated, family trunc share <= 0.4, argmax(t_think) == gold). Needs --cot.
              Main samples keep ddp7's rank-strided placement; aux jobs go (LPT) to the ranks with the lowest main load. Aux grads are
              not per-sample clipped (as d4). Aux draws use their own RNG (seed+1) so the main stream is unchanged.
  --epochs N  (default 2)
Test-only: env D4_DEVICE=cpu runs on CPU/gloo.
---- distill3_ddp7 header ----
distill3_ddp: data-parallel execution of distill3 (identical data, sample order, targets, loss scaling, clip, optimizer; lr and loss
AMENDED per PLAN_V5 §1b: lr 5e-5, + 0.1*(-log primary mass)). Resume-only adapter snapshots every 500 steps (never evaluated).
Each optimizer step: the same 8 samples as distill3 (same seeded micro-batch stream); rank r computes sample(s) r::world at batch size 1,
loss = KL/accum, LoRA grads all-reduced (SUM) == distill3 sum/accum. Only rank 0 logs/saves. Launch: torchrun --nproc_per_node <n_gpu> (run: 4).
Original header follows. PLAN_JEV v4 §3: distill3 = distill2 with the frozen JEV config.
Input: teacher_think.py output (item fields + gold, type, t0, t_think, mass, truncated). Per-type targets from jev_targets.build_target
(think-gated soft targets / Noul clip+force / fallback 0.85 onehot + 0.15 t0); family gate (think acc < 85% at n>=50 -> fallback only).
Loss: KL(target || student) over the option primary tokens at the 1-token eval readout slot, T=1. No CE, no mass term, aux OFF.
Student init: base Gemma-4-12B-it (fresh LoRA). Fixed: r 16, alpha 32, lr 1e-4, 2 epochs, max_len 4096 (no sweep; overrides refused).
usage: python distill3.py --data teacher.jsonl --base /home/ubuntu/hf-gemma --out /home/ubuntu/lora-jev
"""
from __future__ import annotations
import argparse, collections, importlib.util, json, math, os, random, sys, time
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from jev_targets import build_target, family_gate  # noqa: E402
spec = importlib.util.spec_from_file_location("d1prompt", os.environ.get("D1_PROMPT", os.path.join(HERE, "prompt.py")))
P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
# run 7 (PLAN_V5 §1d, PM-approved): exclude the 4 LoRA matrices where run-5/6 gradient spikes concentrate (gd/gm.jsonl)
TARGET = r".*language_model.*layers\.(?!(?:11\.self_attn\.(?:k_proj|o_proj)|0\.self_attn\.o_proj|2\.self_attn\.o_proj)$)\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


DEV = os.environ.get("D4_DEVICE", "cuda")  # "cpu" only for the local gloo test harness


def load_model(base):
    dm = {"": int(os.environ.get("LOCAL_RANK", 0)) if DEV == "cuda" else "cpu"}
    try:
        from transformers import AutoModelForImageTextToText as M
        return M.from_pretrained(base, dtype=torch.bfloat16, device_map=dm, low_cpu_mem_usage=True)
    except Exception as e:
        print("fallback CausalLM:", repr(e)[:160]); from transformers import AutoModelForCausalLM as M
        return M.from_pretrained(base, dtype=torch.bfloat16, device_map=dm, low_cpu_mem_usage=True)


def _argmax(x): return max(range(len(x)), key=x.__getitem__)


def build_aux(tok, a, prompt_of, log=print):
    """aux pools, ported from distill4_ddp.build_data (aux part only): aux1, aux2 = [(ids, s0)]"""
    ENC = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    close = ENC("<channel|>"); st = collections.Counter(); aux1, aux2 = [], []
    def aux_ex(prompt, rat, gold_tok):
        rid = ENC(rat)[: a.max_rat]
        assert prompt.endswith("<channel|>"); pi = ENC(prompt[: -len("<channel|>")])
        fi = pi + rid + close + [gold_tok]
        if len(fi) > a.max_len: st["aux_too_long"] += 1; return None
        return (fi, len(pi))
    pool_ids = {}
    for r in (json.loads(l) for l in open(a.data)):
        if "error" in r: continue
        prompt, prim = prompt_of(r); g = int(r["gold"]); pool_ids[r["id"]] = r
        for c in r.get("cots") or []:
            x = aux_ex(prompt, c["cot"], prim[g]); x and aux1.append(x); st["aux1_cots"] += bool(x)
    if a.data2:
        p3 = [json.loads(l) for l in open(a.data2)]
        fam_n, fam_tr = collections.Counter(), collections.Counter()
        for r in p3:
            if "error" not in r and r.get("t_think"): fam_n[r.get("template")] += 1; fam_tr[r.get("template")] += bool(r.get("truncated"))
        fam_bad = {f for f in fam_n if a.fam_trunc > 0 and fam_tr[f] / fam_n[f] > a.fam_trunc}
        st["p3_fam_trunc_blocked"] = len(fam_bad)
        for r in p3:
            if "error" in r or not r.get("t_think") or not r.get("t0"): st["p3_error"] += 1; continue
            prompt, prim = prompt_of(r); g = int(r["gold"])
            if len(ENC(prompt)) > a.max_len: st["p3_too_long"] += 1; continue
            if len(r["t0"]) != len(prim) or len(r["t_think"]) != len(prim): st["p3_bad_len"] += 1; continue
            use_think = not r.get("truncated") and r.get("template") not in fam_bad
            if use_think and _argmax(r["t_think"]) == g and r.get("think_text"):
                x = aux_ex(prompt, r["think_text"].strip(), prim[g]); x and aux2.append(x); st["aux2_p3"] += bool(x)
    for r in (json.loads(l) for l in open(a.cot)):
        prompt, prim = prompt_of(r); g = int(r["gold"])
        if not 0 <= g < len(prim): st["cot_bad_gold"] += 1; continue
        m = pool_ids.get(r["id"])
        if m is not None:
            if m["state"] != r["state"] or str(m["expected"]) != str(r["expected"]): st["cot_id_state_mismatch"] += 1
            else: st["cot_id_matched"] += 1
        for e in r.get("ext_cot") or []:
            x = aux_ex(prompt, e["text"], prim[g]); x and aux1.append(x); st["aux1_ext"] += bool(x)
        if r.get("qwen_think"):
            x = aux_ex(prompt, r["qwen_think"].strip(), prim[g]); x and aux2.append(x); st["aux2_qwen"] += bool(x)
    assert st["cot_id_state_mismatch"] == 0, "train_cot id matches a teacher_all id with different state/expected"
    log(f"aux_stage1 {len(aux1)} aux_stage2 {len(aux2)} {dict(st)}", flush=True)
    return aux1, aux2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--tok-budget", type=int, default=8192); ap.add_argument("--batch-max-len", type=int, default=1000)
    ap.add_argument("--ce", type=float, default=0.0, help="ablation: + W*CE(gold), KL weight 1-W (default 0 = off)")
    ap.add_argument("--aux", action="store_true", help="ablation: + d4 aux rationale CE (gamma 0.5, 2/step)")
    ap.add_argument("--epochs", type=int, default=2, help="ablation (default 2 = d3)")
    ap.add_argument("--cot", default=None, help="--aux: train_cot.jsonl"); ap.add_argument("--data2", default=None, help="--aux: optional p3 records")
    ap.add_argument("--fam-trunc", type=float, default=0.4)
    a = ap.parse_args(); EP = a.epochs; a.lr, a.epochs, a.r, a.max_len, a.T = 5e-5, 2, 16, 4096, 1.0  # D-amend (PLAN_V5 §1b): lr 1e-4 -> 5e-5 (d2-proven)
    a.epochs = EP; assert 0.0 <= a.ce < 1.0 and EP >= 1 and (a.cot or not a.aux)
    a.gamma, a.aux_per_step, a.stage1_frac, a.max_rat = 0.5, 2, 0.25, 2048
    a.beta = 0.1  # D-amend: + beta * (-log primary-option mass), as distill2/d2 (anchors readout mass; run 4 collapsed at step 388 without it)
    dist.init_process_group('nccl' if DEV == "cuda" else "gloo"); RK, WS = dist.get_rank(), dist.get_world_size()
    if DEV == "cuda": torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    recs = [json.loads(l) for l in open(a.data)]; recs = [r for r in recs if "error" not in r]
    fam = family_gate(recs); data, skipped = [], 0; used = collections.Counter(); per_fam = collections.defaultdict(collections.Counter)
    for r in recs:
        qq = P.as_question(r["question"])
        user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
        prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > a.max_len: skipped += 1; continue
        prim = [g[0] for g in P.readout_ids(tok, qq)]
        f = r.get("template") or r.get("source") or "?"
        tp, ut = build_target(r, n=len(prim), family_ok=fam.get(f, True))
        if len(tp) != len(prim): skipped += 1; continue
        used[ut] += 1; per_fam[f]["n"] += 1; per_fam[f]["kept_think"] += ut
        data.append((ids, prim, tp, r["gold"]))
    if RK: import builtins; builtins.print = lambda *x, **k: None
    print(f"examples {len(data)} skipped {skipped} think_targets {used[True]} fallback {used[False]}", flush=True)
    print(f"ablation: ce {a.ce} aux {a.aux} epochs {a.epochs}", flush=True)
    if a.aux:
        def prompt_of(r):
            qq = P.as_question(r["question"]); user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
            return (tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                    [g[0] for g in P.readout_ids(tok, qq)])
        aux1, aux2 = build_aux(tok, a, prompt_of)
    if RK == 0: json.dump({"families_blocked": sorted(k for k, v in fam.items() if not v), "per_family": per_fam}, open(a.out + ".targets.json", "w"), indent=1)
    model = load_model(a.base); model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=TARGET, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    _ex = [n for n, _ in model.named_modules() if n.endswith(("layers.11.self_attn.k_proj", "layers.11.self_attn.o_proj", "layers.0.self_attn.o_proj", "layers.2.self_attn.o_proj")) and "language_model" in n]
    _bad = [n for n in _ex if any(k.startswith(n + ".lora_") for k, _ in model.named_parameters())]
    _nl = sum(1 for n, _ in model.named_parameters() if "lora_A" in n)
    print(f"run7 exclusion check: excluded={len(_ex)} still_lora={_bad} lora_modules={_nl}", flush=True); assert len(_ex) == 4 and not _bad
    for p_ in [p for p in model.parameters() if p.requires_grad]: dist.broadcast(p_.data, 0)  # identical LoRA init on all ranks
    params = [p for p in model.parameters() if p.requires_grad]
    NP = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(data) * a.epochs / a.accum); warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    def microbatches():
        """identical to distill3: length-bucketed micro-batches of indices, shuffled order, forever"""
        while True:
            idx = list(range(len(data))); random.shuffle(idx)
            for c in range(0, len(idx), 512):
                chunk = sorted(idx[c:c + 512], key=lambda i: len(data[i][0])); mb = []
                for i in chunk:
                    li = len(data[i][0])
                    if li > a.batch_max_len:
                        if mb: yield mb; mb = []
                        yield [i]; continue
                    if mb and ((len(mb) + 1) * max(len(data[j][0]) for j in mb + [i]) > a.tok_budget
                               or min(len(data[j][0]) for j in mb) < 0.9 * li):
                        yield mb; mb = []
                    mb.append(i)
                if mb: yield mb
    mbs = microbatches(); base = model.get_base_model(); gc_state = [True]
    def run_one(i):
        ids, prim, tp, gold = data[i]
        x = torch.tensor([ids], device=DEV); want_ckpt = len(ids) > 1024  # speed: no recompute for short sequences (values unchanged)
        if want_ckpt != gc_state[0]:
            (base.gradient_checkpointing_enable if want_ckpt else base.gradient_checkpointing_disable)(); gc_state[0] = want_ckpt
        lg = model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
        full_lp = torch.log_softmax(lg, -1); opt_logits = lg[prim]; s_lp = torch.log_softmax(opt_logits, -1)
        t = torch.tensor(tp, device=DEV).clamp_min(1e-8); t = t / t.sum()
        kl = (t * (torch.log(t) - s_lp)).sum(); lmass = torch.logsumexp(full_lp[prim], -1)
        mass = math.exp(lmass.item())
        if a.ce > 0:  # distill4_ddp run_main form with alpha = 1 - W
            ce = -full_lp[prim[gold]]
            return (1 - a.ce) * kl + a.ce * ce - a.beta * lmass, [kl.item(), ce.item(), mass, float(opt_logits.argmax().item() == gold)]
        return kl - a.beta * lmass, [kl.item(), 0.0, mass, float(opt_logits.argmax().item() == gold)]
    if a.aux:  # ported from distill4_ddp.py (chunked lm_head CE from last_hidden_state; OOM fix)
        inner, lm_head = base.model, base.lm_head
        cap = (base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config).final_logit_softcapping
        def _ce_chunk(h, y):
            l = lm_head(h)
            if cap is not None: l = torch.tanh(l / cap) * cap
            return torch.nn.functional.cross_entropy(l.float(), y, reduction="sum")
        def run_aux(ex):
            ids, s0 = ex; set_ckpt(len(ids)); x = torch.tensor([ids], device=DEV); n = len(ids) - s0
            h = inner(input_ids=x, logits_to_keep=n + 1, return_dict=True).last_hidden_state
            if h.shape[1] == len(ids): h = h[:, -(n + 1):]
            h = h[0, :-1]; y = x[0, s0:]
            tot = sum(torch.utils.checkpoint.checkpoint(_ce_chunk, h[c:c + 64], y[c:c + 64], use_reentrant=False) for c in range(0, n, 64))
            return tot / n
        def set_ckpt(n):
            want = n > 1024
            if want != gc_state[0]:
                (base.gradient_checkpointing_enable if want else base.gradient_checkpointing_disable)(); gc_state[0] = want
        arng = random.Random(a.seed + 1); s1_end = a.stage1_frac * steps
        cost = lambda L, aux: L * (1.33 if L > 1024 else 1.0) * (1.6 if aux else 1.0)
        print(f"aux on: stage1 steps {math.ceil(s1_end)}", flush=True)
    t0 = time.time(); log = open(a.out + ".log.jsonl", "a") if RK == 0 else None; model.train(); pending = []; hist = []; base_kl = [float('inf')]
    for step in range(steps):
        sel = []
        while len(sel) < a.accum:  # same accounting as distill3: exactly accum samples per step, remainder carried over
            mb = pending.pop() if pending else next(mbs)
            need = a.accum - len(sel)
            if len(mb) > need: pending.append(mb[need:]); mb = mb[:need]
            sel += mb
        st = torch.zeros(6, device=DEV); mx = torch.zeros(1, device=DEV); flat = torch.zeros(NP, device=DEV)
        for i in sel[RK::WS]:
            kl, m = run_one(i); kl.backward()
            # run-6 fix (PLAN_V5 §1c): per-sample grad clip to C=1.0 (same constant as the global clip) before accumulation, so one
            # sample's outlier gradient (layer-11 k_proj / o_proj LoRA-B spikes, gd/gm.jsonl) cannot set the step direction.
            g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params])
            n = g.norm(); assert torch.isfinite(n), "non-finite per-sample grad"
            flat += g * (torch.clamp(1.0 / (n + 1e-6), max=1.0) / a.accum); opt.zero_grad(set_to_none=True)
            st += torch.tensor(m + [1.0, float(n.item() > 1.0)], device=DEV); mx = torch.maximum(mx, n.reshape(1))
            if a.aux and DEV == "cuda": del kl, g; torch.cuda.empty_cache()  # OOM fix (d4)
        if a.aux:
            s1 = step < s1_end and bool(aux1); pool = (aux1 if s1 else aux2) or aux1; sa = torch.zeros(2, device=DEV); amx = torch.zeros(1, device=DEV)
            draws = [arng.randrange(len(pool)) for _ in range(a.aux_per_step)] if pool else []
            load = [sum(cost(len(data[i][0]), False) for i in sel[q::WS]) for q in range(WS)]  # main placement fixed (ddp7 stride)
            for k in sorted(range(len(draws)), key=lambda k: (-len(pool[draws[k]][0]), k)):  # LPT: longest aux -> least-loaded rank
                q = min(range(WS), key=lambda q: (load[q], q)); load[q] += cost(len(pool[draws[k]][0]), True)
                if q == RK:
                    la = run_aux(pool[draws[k]]); la.backward()  # unweighted; clip then weight (audit fix 2)
                    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params])
                    n = g.norm(); assert torch.isfinite(n), "non-finite aux grad"
                    flat += g * (torch.clamp(1.0 / (n + 1e-6), max=1.0) * a.gamma / a.aux_per_step)  # per-sample clip C=1 on the raw aux grad, then weight gamma/aux_per_step
                    opt.zero_grad(set_to_none=True); sa += torch.tensor([la.item(), 1.0], device=DEV); amx = torch.maximum(amx, n.reshape(1))
                    del g
                    del la
                    if DEV == "cuda": torch.cuda.empty_cache()  # OOM fix (fragmentation)
            dist.all_reduce(sa)
            dist.all_reduce(amx, op=dist.ReduceOp.MAX)
        dist.all_reduce(flat); dist.all_reduce(st); dist.all_reduce(mx, op=dist.ReduceOp.MAX); o = 0
        for p in params:
            n = p.numel(); p.grad = flat[o:o + n].view_as(p).to(p.dtype); o += n
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        seen = int(st[4].item()); tot = dict(zip(["kl", "ce", "mass", "acc"], st[:4].tolist()))
        rec = {"step": step + 1, "of": steps, "samples": seen, **{k: round(v / seen, 4) for k, v in tot.items()}, "lr": sched.get_last_lr()[0],
               "s": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if DEV == "cuda" else 0.0, "gnorm": round(gn, 4), "ps_gnorm_max": round(mx.item(), 2), "ps_clipped": int(st[5].item())}
        if a.aux: rec["aux"] = round(sa[0].item() / max(1.0, sa[1].item()), 4); rec["stage"] = 1 if s1 else 2; rec["aux_gnorm_max"] = round(amx.item(), 2)
        if RK == 0: log.write(json.dumps(rec) + "\n"); log.flush()
        # guard (PLAN_V5 §1): distill2's "primary mass < 0.5 x5" fires on the base model's normal state under a pure-KL loss; replaced by
        # divergence/collapse checks: NaN/inf KL; 50-step mean KL > 2x mean of steps 1-50 after step 300; 50-step mean primary mass < 0.05.
        hist.append((rec["kl"], rec["mass"])); w = hist[-50:]; mk = sum(x[0] for x in w) / len(w); mm = sum(x[1] for x in w) / len(w)
        if step == 49: base_kl[0] = mk
        why = ("nan/inf kl" if not math.isfinite(rec["kl"]) else "kl diverged" if step >= 300 and mk > 2 * base_kl[0]
               else "mass collapse" if step >= 49 and mm < 0.05 else "mass collapse (10-step)" if step >= 9 and sum(x[1] for x in hist[-10:]) / 10 < 0.05 else None)
        if why: print("ABORT:", why, rec, flush=True); dist.destroy_process_group(); sys.exit(3)
        if (step + 1) % 10 == 0 or step == 0: print(rec, flush=True)
        if RK == 0 and (step + 1) % 500 == 0: model.save_pretrained(a.out + f"/resume-{step + 1}")  # crash-resume only; final checkpoint is the only one evaluated
    if RK == 0: model.save_pretrained(a.out); tok.save_pretrained(a.out); print("SAVED", a.out)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
