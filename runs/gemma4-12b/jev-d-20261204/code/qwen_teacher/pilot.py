"""M1 pilot (PLAN_M1 §8 B3): 500 items on ONE instance -> throughput, gates, teacher calibration, re-plan under the $60 cap.

run     builds the 500-item mixed list (smoke_items.py) and runs teacher.py on it (resumable), then writes the report.
report  from teacher.py output (+ .progress.json) only; no server needed.

Gates: G-T0 mean option mass >= 0.95; G-T1 teacher accuracy (argmax of the sample-mean) >= 95 % on items with gold;
       G-T2 early: program acceptance (items with >= 1 program passing A1(+A2); A3 deferred unless done) >= 30 %.
Calibration: ECE (15 equal-width bins on max prob) of the sample-mean, and a temperature T fitted by NLL on items with gold
       (p_T ∝ p^(1/T), grid 0.20..5.00); ECE after T. "argmax == gold" drop rate per source.
Re-plan: tokens per item-sample measured (think + 1 + program); instance-hours = tokens / (tok/s * 3600) at the measured
       aggregate tok/s of one instance; cost at each --price; fits = cost <= remaining budget (cap - ledger spent).

usage: python pilot.py run --url http://localhost:8000 --out pilot.jsonl [--k 4]
       python pilot.py report --out pilot.jsonl --report PILOT_REPORT.md [--ledger ledger.json] [--price 2.5 3.0]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# §3 set sizes (items) and the drop order of §6/§8 B3
SETS = {"pool": 19832, "dset": 23865, "pset": 33848, "ja": 5086}  # inputs/MANIFEST.md (full M1 set)
SCENARIOS = [  # samples per set (pool, D-set, P-set); ja always at its origin K (~2.7 avg); first row = the FULL plan (no cuts)
    (2, 2, 4), (4, 4, 4), (1, 1, 2)]
JA_K = 2.7


def ece(conf, hit, bins=15):
    tot, n = 0.0, len(conf)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0)]
        if idx:
            tot += len(idx) / n * abs(statistics.mean(hit[i] for i in idx) - statistics.mean(conf[i] for i in idx))
    return tot


def temp_scale(p, T):
    lg = [math.log(max(x, 1e-12)) / T for x in p]; m = max(lg)
    ex = [math.exp(x - m) for x in lg]; s = sum(ex)
    return [x / s for x in ex]


def fit_T(P, G):
    best = None
    for i in range(20, 501, 2):
        T = i / 100
        nll = -sum(math.log(max(temp_scale(p, T)[g], 1e-12)) for p, g in zip(P, G)) / len(P)
        if best is None or nll < best[1]:
            best = (T, nll)
    return best


def calib(recs):
    gl = [r for r in recs if r["gold"] is not None]
    P = [r["probs_mean"] for r in gl]; G = [r["gold"] for r in gl]
    if not P:
        return {}
    conf = [max(p) for p in P]; hit = [int(max(range(len(p)), key=p.__getitem__) == g) for p, g in zip(P, G)]
    nll1 = -sum(math.log(max(p[g], 1e-12)) for p, g in zip(P, G)) / len(P)
    T, nllT = fit_T(P, G)
    PT = [temp_scale(p, T) for p in P]
    return {"n": len(P), "ece": ece(conf, hit), "nll": nll1, "T": T, "nll_T": nllT, "ece_T": ece([max(p) for p in PT], hit)}


def load_ledger(path):
    if not path or not os.path.exists(path):
        return {"cap_usd": 60.0, "entries": []}
    return json.load(open(path))


def ledger_spent(L):
    return sum(e["actual_usd"] if e.get("actual_usd") is not None else e.get("reserved_usd", 0.0) for e in L["entries"])


def report(a):
    recs = [json.loads(l) for l in open(a.out)][: a.n] if a.n else [json.loads(l) for l in open(a.out)]
    prog_p = a.out + ".progress.json"
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    S = [s for r in recs for s in r["samples"]]
    gen_tok = sum(r["gen_tokens"] for r in recs)
    el = prog.get("elapsed_total_s") or 0
    tok_s = (prog.get("gen_tokens_total") or gen_tok) / el if el else float("nan")
    if a.tok_s:
        tok_s = a.tok_s  # override: rate measured separately (e.g. after the concurrency fix / another model)
    think_mean = statistics.mean(s["think_tokens"] for s in S)
    k = recs[0]["k"]
    progs = [s["program"] for r in recs if r.get("program_item") for s in r["samples"]]
    prog_tok = statistics.mean([p.get("n_tok", 0) + p.get("fallback_n_tok", 0) for p in progs]) if progs else 0.0
    mass = statistics.mean(r["mass_mean"] for r in recs)
    gl = [r for r in recs if r["correct"] is not None]
    acc = statistics.mean(r["correct"] for r in gl) if gl else float("nan")
    pitems = [r for r in recs if r.get("program_item")]
    acc_items = sum(bool(r.get("programs_selected")) for r in pitems)
    gt2 = acc_items / len(pitems) if pitems else float("nan")
    a3_deferred = any(r.get("a3_status") == "deferred" for r in pitems)
    cal = calib(recs)
    by_src = collections.defaultdict(lambda: [0, 0])
    for r in gl:
        by_src[r["src"]][0] += 1; by_src[r["src"]][1] += (not r["correct"])
    L = load_ledger(a.ledger); spent = ledger_spent(L); remaining = L.get("cap_usd", 60.0) - spent
    gates = [("G-T0 mean option mass >= 0.95", f"{mass:.4f}", mass >= 0.95),
             ("G-T1 accuracy on gold >= 95 %", f"{acc:.3%} (n={len(gl)})", acc >= 0.95),
             (f"G-T2 early program acceptance >= 30 % ({'A1+A2, A3 deferred' if a3_deferred else 'A1-A3'})",
              f"{gt2:.1%} ({acc_items}/{len(pitems)})", gt2 >= 0.30)]
    L_ = [f"# M1 pilot report (Qwen3.8-27B-FP8 teacher, 1x g6e.2xlarge)", "",
          f"Source: `{os.path.basename(a.out)}` — {len(recs)} items, K={k} thinking samples/item, {len(S)} samples, "
          f"effort={recs[0].get('effort') or 'template default (xhigh)'}.", "",
          "## Throughput", "",
          f"- wall time (cumulative over resumes): {el/3600:.2f} h; generated tokens: {prog.get('gen_tokens_total', gen_tok):,}",
          f"- aggregate generation rate: **{tok_s:,.0f} tok/s** per instance",
          f"- mean thinking length: **{think_mean:,.0f} tokens** (median {statistics.median(s['think_tokens'] for s in S):,.0f}; "
          f"truncated {sum(s['truncated'] for s in S)}/{len(S)})",
          f"- mean program tokens per program sample: {prog_tok:.1f}; fallback used: "
          f"{sum(p['mode'] == 'fallback_nothink' for p in progs)}/{len(progs)}; grammar ok {sum(bool(p['grammar_ok']) for p in progs)}/{sum(p['grammar_ok'] is not None for p in progs)}, over 100 tok {sum(p['grammar_ok'] is None for p in progs)}",
          f"- items/hour at K={k}: {len(recs)/(el/3600) if el else float('nan'):,.0f}", "",
          "## Gates", "", "| gate | value | pass |", "|---|---|---|"]
    L_ += [f"| {g} | {v} | {'PASS' if ok else 'FAIL'} |" for g, v, ok in gates]
    L_ += ["", "## Teacher calibration (sample-mean probabilities, items with gold)", ""]
    if cal:
        L_ += [f"- n={cal['n']}; ECE {cal['ece']:.4f}; NLL {cal['nll']:.4f}",
               f"- fitted temperature **T = {cal['T']:.2f}** (NLL {cal['nll_T']:.4f}, ECE after T {cal['ece_T']:.4f})"]
    L_ += ["", "argmax≠gold drop rate per source:", "", "| source | items with gold | dropped | rate |", "|---|---|---|---|"]
    L_ += [f"| {s} | {n} | {d} | {d/n:.1%} |" for s, (n, d) in sorted(by_src.items(), key=lambda x: str(x[0]))]
    # ---- re-plan
    L_ += ["", "## Re-plan under the cap", "",
           f"Ledger: cap ${L.get('cap_usd', 60.0):.2f}, spent ${spent:.2f} (incl. reservations of open boots), "
           f"**remaining ${remaining:.2f}**. Set sizes (items): " + ", ".join(f"{k_}={v:,}" for k_, v in SETS.items()) + ".",
           f"Per item-sample tokens: think {think_mean:,.0f} + 1 scoring; P-set adds {prog_tok:.0f} program tokens. "
           f"Rate {tok_s:,.0f} tok/s/instance (measured). Wall time per instance capped at {a.max_hours} h by the watcher.", ""]
    hdr = "| samples (pool, D, P) | M tokens | GPU-h | " + " | ".join(f"cost @${p}/h" for p in a.price) + \
          " | instances for ≤ " + f"{a.max_hours} h wall | fits remaining @${max(a.price)} |"
    L_ += [hdr, "|" + "---|" * (5 + len(a.price))]
    for sp, sd, spp in SCENARIOS:
        tok = (SETS["pool"] * sp + SETS["dset"] * sd + SETS["ja"] * JA_K) * (think_mean + 1) + \
              SETS["pset"] * spp * (think_mean + 1 + prog_tok)
        h = tok / (tok_s * 3600) if tok_s == tok_s and tok_s > 0 else float("nan")
        inst = max(1, math.ceil(h / a.max_hours)) if h == h else 0
        costs = [h * p for p in a.price]
        L_.append(f"| {sp}, {sd}, {spp} | {tok/1e6:,.0f} | {h:,.1f} | " + " | ".join(f"${c:,.0f}" for c in costs) +
                  f" | {inst}{' (> 7: vCPU quota)' if inst > 7 else ''} | {'yes' if max(costs) <= remaining else 'NO'} |")
    if tok_s == tok_s and tok_s > 0:
        tok = (SETS["pool"] * 2 + SETS["dset"] * 2 + SETS["ja"] * JA_K) * (think_mean + 1) + SETS["pset"] * 4 * (think_mean + 1 + prog_tok)
        h = tok / (tok_s * 3600)
        L_ += ["", "### FULL input set (no cuts; K 2/2/4 + ja) at the measured rate", "",
               "| instances | wall h | instance-h | " + " | ".join(f"$ @{p}" for p in a.price) + " |", "|" + "---|" * (3 + len(a.price))]
        for n in range(1, 8):
            L_.append(f"| {n} | {h / n:,.1f} | {h:,.1f} | " + " | ".join(f"${h * p:,.0f}" for p in a.price) + " |")
    # largest D-set that fits at (2,1,4) dropping per §6 order would be computed by the operator; give the per-1k-item costs
    per1k = (think_mean + 1) * 1000 / (tok_s * 3600) if tok_s == tok_s and tok_s > 0 else float("nan")
    L_ += ["", f"Cost per 1,000 item-samples: {per1k:.2f} GPU-h = " + ", ".join(f"${per1k*p:.2f} @${p}" for p in a.price) +
           ". Drop order if nothing fits: ja mirror → NuminaMath → D-set size (§6).", "",
           "A4 placebo and A3 (Gemma d3 readout) are pending: `teacher.py a3 --placebo 500` on a box serving the d3 LoRA.", ""]
    open(a.report, "w").write("\n".join(L_))
    print("\n".join(L_[:30]))
    failed = [g for g, v, ok in gates if not ok]
    if failed:
        print("GATE_FAIL: " + "; ".join(failed), flush=True)
    return 0 if not failed else 4


def run(a):
    items = os.path.join(os.path.dirname(os.path.abspath(a.out)), "pilot_items.jsonl")
    if not os.path.exists(items):
        subprocess.run([sys.executable, os.path.join(HERE, "smoke_items.py"), "--out", items, "--n", str(a.n)], check=True)
    cmd = [sys.executable, os.path.join(HERE, "teacher.py"), "run", "--url", a.url, "--tok", a.tok, "--data", items, "--out", a.out,
           "--k", str(a.k), "--workers", str(a.workers)] + (["--effort", a.effort] if a.effort else [])
    rc = subprocess.run(cmd).returncode
    code = report(a)
    if rc:
        print(f"teacher.py exited {rc} (3 = G-T0 running-mass gate)", flush=True)
        return rc
    return code


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True); p.add_argument("--report", default=os.path.join(HERE, "PILOT_REPORT.md"))
        p.add_argument("--n", type=int, default=500); p.add_argument("--ledger", default=os.path.join(HERE, "ledger.json"))
        p.add_argument("--price", type=float, nargs="+", default=[2.5, 3.0]); p.add_argument("--max-hours", type=float, default=3.0)
        p.add_argument("--tok-s", type=float, default=None, help="override the aggregate generated tok/s per instance")
        if name == "run":
            p.add_argument("--url", default="http://localhost:8000"); p.add_argument("--tok", default="/home/ubuntu/qwen38-fp8")
            p.add_argument("--k", type=int, default=4); p.add_argument("--workers", type=int, default=32); p.add_argument("--effort")
    a = ap.parse_args()
    sys.exit((run if a.cmd == "run" else report)(a) or 0)


if __name__ == "__main__":
    main()
