"""Teacher A/B vs the FP8 reference on the same item ids (same prompts, K, readout).
usage: python ab_compare.py --ref pilot.jsonl --ids ab_ids.txt --model NAME=out.jsonl[:server.log] ... --report AB_REPORT_metrics.md"""
import argparse, json, math, os, re, statistics as S

ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--ids", required=True)
ap.add_argument("--model", nargs="+", required=True); ap.add_argument("--report", required=True); a = ap.parse_args()
ids = [l.strip() for l in open(a.ids) if l.strip()]


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


def argmax(p): return max(range(len(p)), key=p.__getitem__)


def kl(p, q): return sum(x * math.log(max(x, 1e-9) / max(y, 1e-9)) for x, y in zip(p, q) if x > 0)


def summary(R):
    S_ = [s for r in R for s in r["samples"]]
    pi = [r for r in R if r.get("program_item")]
    return {"n": len(R), "acc": S.mean(r["correct"] for r in R if r["correct"] is not None), "mass": S.mean(r["mass_mean"] for r in R),
            "think": S.mean(s["think_tokens"] for s in S_), "trunc": sum(s["truncated"] for s in S_),
            "prog_acc": (sum(bool(r.get("programs_selected")) for r in pi) / len(pi)) if pi else float("nan"), "n_prog": len(pi)}


def server_stats(log):
    if not log or not os.path.exists(log): return {}
    run, kv, gen = [], [], []
    for l in open(log, errors="ignore"):
        m = re.search(r"generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs.*?KV cache usage: ([\d.]+)%", l)
        if m: gen.append(float(m[1])); run.append(int(m[2])); kv.append(float(m[3]))
    if not run: return {}
    return {"max_running": max(run), "max_kv_pct": max(kv), "peak_gen_tok_s_10s": max(gen)}


ref = load(a.ref)
rows = []
for spec in a.model:
    name, rest = spec.split("=", 1); out, _, log = rest.partition(":")
    M = load(out); common = [i for i in ids if i in M and i in ref]
    R0, R1 = [ref[i] for i in common], [M[i] for i in common]
    agree = S.mean(argmax(x["probs_mean"]) == argmax(y["probs_mean"]) for x, y in zip(R0, R1))
    dp = S.mean(abs(p - q) for x, y in zip(R0, R1) for p, q in zip(x["probs_mean"], y["probs_mean"]))
    k = S.mean(kl(x["probs_mean"], y["probs_mean"]) for x, y in zip(R0, R1))
    s0, s1 = summary(R0), summary(R1)
    prog = {}
    pp = out + ".progress.json"
    if os.path.exists(pp): prog = json.load(open(pp))
    rows.append((name, len(common), agree, s1["acc"] - s0["acc"], dp, k, s0, s1, prog, server_stats(log)))
L = ["| model | n | top-answer agree | acc (ref → model) | Δacc pp | mean abs dp | KL(ref‖model) | mass | think tok (ref → model) | "
     "program acc (ref → model) | gen tok/s | items/h | max running | max KV % |", "|" + "---|" * 14]
for name, n, ag, da, dp, k, s0, s1, prog, sv in rows:
    L.append(f"| {name} | {n} | {ag:.1%} | {s0['acc']:.1%} → {s1['acc']:.1%} | {100*da:+.1f} | {dp:.4f} | {k:.4f} | {s1['mass']:.4f} | "
             f"{s0['think']:.0f} → {s1['think']:.0f} | {s0['prog_acc']:.0%} → {s1['prog_acc']:.0%} (n={s1['n_prog']}) | "
             f"{prog.get('gen_tok_per_s', float('nan'))} | {prog.get('items_per_hour', float('nan'))} | {sv.get('max_running', '?')} | {sv.get('max_kv_pct', '?')} |")
open(a.report, "w").write("\n".join(L) + "\n"); print("\n".join(L))
