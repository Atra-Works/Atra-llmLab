"""distill3_ddp: data-parallel execution of distill3 (identical data, sample order, targets, loss scaling, clip, optimizer; lr and loss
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
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from jev_targets import build_target, family_gate  # noqa: E402
spec = importlib.util.spec_from_file_location("d1prompt", os.environ.get("D1_PROMPT", os.path.join(HERE, "prompt.py")))
P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
# run 7 (PLAN_V5 §1d, PM-approved): exclude the 4 LoRA matrices where run-5/6 gradient spikes concentrate (gd/gm.jsonl)
TARGET = r".*language_model.*layers\.(?!(?:11\.self_attn\.(?:k_proj|o_proj)|0\.self_attn\.o_proj|2\.self_attn\.o_proj)$)\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def load_model(base):
    try:
        from transformers import AutoModelForImageTextToText as M
        return M.from_pretrained(base, dtype=torch.bfloat16, device_map={"": int(os.environ.get("LOCAL_RANK", 0))}, low_cpu_mem_usage=True)
    except Exception as e:
        print("fallback CausalLM:", repr(e)[:160]); from transformers import AutoModelForCausalLM as M
        return M.from_pretrained(base, dtype=torch.bfloat16, device_map={"": int(os.environ.get("LOCAL_RANK", 0))}, low_cpu_mem_usage=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--tok-budget", type=int, default=8192); ap.add_argument("--batch-max-len", type=int, default=1000)
    a = ap.parse_args(); a.lr, a.epochs, a.r, a.max_len, a.T = 5e-5, 2, 16, 4096, 1.0  # D-amend (PLAN_V5 §1b): lr 1e-4 -> 5e-5 (d2-proven)
    a.beta = 0.1  # D-amend: + beta * (-log primary-option mass), as distill2/d2 (anchors readout mass; run 4 collapsed at step 388 without it)
    dist.init_process_group('nccl'); RK, WS = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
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
        x = torch.tensor([ids], device="cuda"); want_ckpt = len(ids) > 1024  # speed: no recompute for short sequences (values unchanged)
        if want_ckpt != gc_state[0]:
            (base.gradient_checkpointing_enable if want_ckpt else base.gradient_checkpointing_disable)(); gc_state[0] = want_ckpt
        lg = model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
        full_lp = torch.log_softmax(lg, -1); opt_logits = lg[prim]; s_lp = torch.log_softmax(opt_logits, -1)
        t = torch.tensor(tp, device="cuda").clamp_min(1e-8); t = t / t.sum()
        kl = (t * (torch.log(t) - s_lp)).sum(); lmass = torch.logsumexp(full_lp[prim], -1)
        mass = math.exp(lmass.item())
        return kl - a.beta * lmass, [kl.item(), 0.0, mass, float(opt_logits.argmax().item() == gold)]
    t0 = time.time(); log = open(a.out + ".log.jsonl", "a") if RK == 0 else None; model.train(); pending = []; hist = []; base_kl = [float('inf')]
    for step in range(steps):
        sel = []
        while len(sel) < a.accum:  # same accounting as distill3: exactly accum samples per step, remainder carried over
            mb = pending.pop() if pending else next(mbs)
            need = a.accum - len(sel)
            if len(mb) > need: pending.append(mb[need:]); mb = mb[:need]
            sel += mb
        st = torch.zeros(6, device="cuda"); mx = torch.zeros(1, device="cuda"); flat = torch.zeros(NP, device="cuda")
        for i in sel[RK::WS]:
            kl, m = run_one(i); kl.backward()
            # run-6 fix (PLAN_V5 §1c): per-sample grad clip to C=1.0 (same constant as the global clip) before accumulation, so one
            # sample's outlier gradient (layer-11 k_proj / o_proj LoRA-B spikes, gd/gm.jsonl) cannot set the step direction.
            g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float() for p in params])
            n = g.norm(); assert torch.isfinite(n), "non-finite per-sample grad"
            flat += g * (torch.clamp(1.0 / (n + 1e-6), max=1.0) / a.accum); opt.zero_grad(set_to_none=True)
            st += torch.tensor(m + [1.0, float(n.item() > 1.0)], device="cuda"); mx = torch.maximum(mx, n.reshape(1))
        dist.all_reduce(flat); dist.all_reduce(st); dist.all_reduce(mx, op=dist.ReduceOp.MAX); o = 0
        for p in params:
            n = p.numel(); p.grad = flat[o:o + n].view_as(p).to(p.dtype); o += n
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        seen = int(st[4].item()); tot = dict(zip(["kl", "ce", "mass", "acc"], st[:4].tolist()))
        rec = {"step": step + 1, "of": steps, "samples": seen, **{k: round(v / seen, 4) for k, v in tot.items()}, "lr": sched.get_last_lr()[0],
               "s": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "gnorm": round(gn, 4), "ps_gnorm_max": round(mx.item(), 2), "ps_clipped": int(st[5].item())}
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
