"""PLAN_JEV §4-E (EVEN only): per-type temperature for the d3 candidate, fit on OD EVEN + dev3 EVEN by NLL, constrained so the Noul
band-miss rate (share 0.2<P(yes)<0.8) does not rise vs uncalibrated (T=1). Reports §2 metrics per type, before/after.
Types from the item question.type (choice / noul / score). usage: e_calib.py (run in d-20261204/)"""
import json, math, collections
def L(p): return [json.loads(l) for l in open(p)]
items = {r["id"]: r for f in ("od_even_eval.jsonl", "dev3_even_eval.jsonl") for r in L(f)}
recs = [r for f in ("d3_od_even.jsonl", "d3_dev3_even.jsonl") for r in L(f) if "logits" in r]
def sm(z, T): m = max(z); e = [math.exp((x - m) / T) for x in z]; s = sum(e); return [x / s for x in e]
def ece(conf, hit, B=15):
    b = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for c, h in zip(conf, hit): k = min(B - 1, int(c * B)); b[k][0] += 1; b[k][1] += c; b[k][2] += h
    return sum(abs(v[1] - v[2]) for v in b.values()) / max(1, len(conf))
def metrics(rows, typ, T):
    P = [sm(r["logits"], T) for r in rows]; g = [r["gold"] for r in rows]; n = len(rows)
    nll = -sum(math.log(max(p[y], 1e-12)) for p, y in zip(P, g)) / n; acc = sum(p.index(max(p)) == y for p, y in zip(P, g)) / n
    out = {"n": n, "T": T, "nll": round(nll, 4), "acc": round(acc, 4)}
    if typ == "noul":  # index 0 = yes (student_probs: gold 0 if expected == yes)
        py = [p[0] for p in P]; out["ece_yes"] = round(ece(py, [y == 0 for y in g]), 4); out["band_miss"] = round(sum(0.2 < x < 0.8 for x in py) / n, 4)
    else:
        out["ece"] = round(ece([max(p) for p in P], [p.index(max(p)) == y for p, y in zip(P, g)]), 4)
        if typ == "choice": out["tvd"] = round(sum(1 - p[y] for p, y in zip(P, g)) / n, 4)
        if typ == "score":
            out["nrps"] = round(sum(sum((sum(p[:k + 1]) - (1 if y <= k else 0)) ** 2 for k in range(len(p) - 1)) / (len(p) - 1) for p, y in zip(P, g)) / n, 4)
    return out
grid = [round(math.exp(math.log(0.05) + i * (math.log(20) - math.log(0.05)) / 400), 4) for i in range(1, 400)]
by = collections.defaultdict(list)
for r in recs: by[items[r["id"]]["question"]["type"]].append(r)
res = {"label": "in-sample (fit and reported on the same EVEN sets; allowed by v4 §4-E)", "procedure": "per-type T, NLL grid (calibrate.py grid), fit on d3 OD EVEN + dev3 EVEN; Noul constraint band_miss(T) <= band_miss(1)", "types": {}}
for typ, rows in by.items():
    base = metrics(rows, typ, 1.0); cand = []
    for T in grid:
        m = metrics(rows, typ, T)
        if typ == "noul" and m["band_miss"] > base["band_miss"]: continue
        cand.append((m["nll"], T))
    T = min(cand)[1] if cand else 1.0
    res["types"][typ] = {"before": base, "after": metrics(rows, typ, T), "T": T}
json.dump(res, open("E_calibration.json", "w"), indent=1); print(json.dumps(res, indent=1))
