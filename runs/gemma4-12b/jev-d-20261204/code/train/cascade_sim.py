"""PLAN_V5 §3 L2: offline cascade selection (OD EVEN) and confirmation (dev3 EVEN).
Inputs (all EVEN, eval-copy ids with #r):
  d3_{ds}.jsonl          stage-1 records (student_probs, d3 LoRA scale 1): logits, gold
  think_{ds}.jsonl       stage-2 records (cascade.py --tau 2 --no-lora on a base-only server, budget 768, cuts 64..512): pred (full),
                         think_tokens, truncated, cut{c: pred}
  T_d3.json              stage-1 temperature (crc32 half of OD EVEN; NOT the E per-type T)
  F_serving.json         measured: raw 1-token p50 (s1_sec), think prefill sec (pre_sec), decode tok/s (tps), prompt tokens
Stage-2 prediction at budget B: full pred if think_tokens <= B and not truncated, else cut[B] (readout after first B thought tokens).
Per-item raw latency: s1_sec + [stage2] (pre_sec + min(think_tokens, B)/tps). Adjusted = 2*raw + 0.15.
Constraints (all required): stage-2 share <= 0.35 (keeps p50 on the 1-token path); raw worst case (max stage-1 + measured max real stage-2 pass at B over 20 stratified + 10 longest prompts) <= 4.0 s (adj 8.15 s, PLAN_V5 L2), p50 adj <= 1.233; token proxy mean(prompt + 1 + stage2 share * (think_prompt + B_used)) <= 0.8 * 2870 (labelled approx: board GPU-time
formula not public). Selection: on OD EVEN maximise accuracy over tau in {0.80..0.99 step 0.01} x B in {64,128,192,256,384,512} meeting
constraints; ties -> smaller B, then higher tau. Confirmation: frozen (tau, B) applied to dev3 EVEN; gain vs d3 1-token, template-stratified
paired bootstrap 10k seed 0; confirm iff CI lb > 0 and constraints hold on dev3 EVEN.
usage: cascade_sim.py   (run in d-20261204/)"""
import json, math, random, collections
def L(p): return [json.loads(l) for l in open(p)]
T = json.load(open("T_d3.json"))["T_global"]; F = json.load(open("F_serving.json"))
S1, S1MAX, PRE, TPS = F["latency"]["raw_p50"], F["latency"]["raw_max"], F["think"]["prefill_sec_p50"], F["think"]["decode_tok_per_sec"]
ST2 = {int(k): v for k, v in F["stage2_sec"].items()}  # measured real stage-2 pass per B (prefill + B tokens + readout)
CUTS = [64, 128, 192, 256, 384, 512]; TAUS = [round(0.80 + 0.01 * i, 2) for i in range(20)]
def sm(z): m = max(z); e = [math.exp((x - m) / T) for x in z]; s = sum(e); return [x / s for x in e]
COV = {}
def load(ds):
    items = {r["id"]: r for r in L(f"{ds}_eval.jsonl")}; s1 = {r["id"]: r for r in L(f"d3_{ds}.jsonl")}; s2 = {r["id"]: r for r in L(f"think_{ds}.jsonl")}
    tok = F["tokens"][f"{ds}_eval.jsonl"]["mean"]; out = []
    e1 = sum(1 for i in items if "logits" not in s1.get(i, {})); e2 = sum(1 for i in items if "pred" not in s2.get(i, {}) or "error" in s2.get(i, {}))
    COV[ds] = {"n": len(items), "stage1_missing_or_error": e1, "stage2_missing_or_error": e2}
    assert len(set(items) - set(s1)) == 0 and len(set(items) - set(s2)) == 0, f"coverage {ds}"
    assert e1 <= 0.005 * len(items) and e2 <= 0.005 * len(items), f"error rate {ds} {e1} {e2}"
    for i, it in items.items():
        a = s1.get(i, {}); b = s2.get(i, {})
        p = sm(a["logits"]) if "logits" in a else None
        out.append({"id": i, "t": it["template_id"], "gold": a.get("gold", b.get("gold")), "conf": max(p) if p else 0.0,
                    "p1": p.index(max(p)) if p else None, "s2": b})
    return out, tok
def s2_pred(b, B):
    if "error" in b or "pred" not in b: return None, B
    tt = b.get("think_tokens") or 0
    if tt <= B and not b.get("truncated"): return b["pred"], tt
    c = (b.get("cut") or {}).get(str(B)); return c, B
def run(rows, tok, tau, B):
    ok, n2, lat, used = [], 0, [], []
    for r in rows:
        if r["p1"] is None: ok.append(0); lat.append(S1); continue  # stage-1 error: wrong in both arms (no stage-2 rescue)
        if r["conf"] >= tau: ok.append(int(r["p1"] == r["gold"])); lat.append(S1); continue
        n2 += 1; pr, u = s2_pred(r["s2"], B); used.append(u); ok.append(int(pr is not None and pr == r["gold"])); lat.append(S1 + PRE + u / TPS)  # typical-case model for the p50 only
    n = len(rows); share = n2 / n; worst_raw = S1MAX + ST2[B]["max"]; worst_adj = 2 * worst_raw + 0.15  # measured p95s, real stage-2 pass
    ub = sum(used) / max(1, len(used)); tokp = tok + 1 + share * (tok + ub + tok + ub)  # think prompt+thought, readout re-sends prompt+thought
    lat.sort(); return {"acc": sum(ok) / n, "ok": ok, "share2": share, "p50_adj": 2 * lat[n // 2] + 0.15, "worst_adj": worst_adj, "tok_proxy": tokp,
                        "worst_raw": worst_raw, "feasible": share <= 0.35 and worst_raw <= 4.0 and 2 * lat[n // 2] + 0.15 <= 1.233 and tokp <= 0.8 * 2870}
def boot(rows, a, b):
    st = collections.defaultdict(list)
    for r, x, y in zip(rows, a, b): st[r["t"]].append(x - y)
    g = random.Random(0); n = len(rows); bs = sorted(sum(sum(g.choices(v, k=len(v))) for v in st.values()) / n for _ in range(10000))
    return [100 * bs[249], 100 * bs[9749]]
od, tod = load("od_even"); best = None; grid = []
for tau in TAUS:
    for B in CUTS:
        m = run(od, tod, tau, B); grid.append({"tau": tau, "B": B, **{k: v for k, v in m.items() if k != "ok"}})
        if m["feasible"] and (best is None or (m["acc"], -B, tau) > (best[0], -best[2], best[1])): best = (m["acc"], tau, B)
res = {"coverage": COV, "T_stage1": T, "S1": S1, "PRE": PRE, "TPS": TPS, "grid_od_even": grid}
if best is None: res["selected"] = None; res["verdict"] = "NO_FEASIBLE_CONFIG"
else:
    _, tau, B = best; res["selected"] = {"tau": tau, "B": B}
    out = {}
    for ds in ("od_even", "dev3_even"):
        rows, tk = (od, tod) if ds == "od_even" else load(ds); m = run(rows, tk, tau, B); base = [int(r["p1"] == r["gold"]) for r in rows]
        out[ds] = {k: v for k, v in m.items() if k != "ok"} | {"acc_d3_1tok": sum(base) / len(rows), "gain_ci95_pp": boot(rows, m["ok"], base), "n": len(rows)}
    res["eval"] = out; d = out["dev3_even"]
    res["verdict"] = "CONFIRMED" if d["gain_ci95_pp"][0] > 0 and d["feasible"] else "NOT_CONFIRMED"
    res["note"] = "selection on OD EVEN (in-sample for OD); dev3 EVEN is the confirmation; latency/cost from L40S measurements (board: RTX PRO 6000)"
json.dump(res, open("cascade_result.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "grid_od_even"}, indent=1))
