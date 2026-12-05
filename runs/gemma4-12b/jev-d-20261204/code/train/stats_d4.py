"""PLAN_D rev2 §6-7: harness check, gate stats, decision. Run AFTER T_d3.json exists (T is non-gating; accuracy = argmax)."""
import json, random, collections, math, os, sys
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D)
PAIR_T = {"negation_pair_gen", "option_order", "perturb_pair"}
def L(p): return [json.loads(l) for l in open(p)]
items = {"od_even": L("od_even_eval.jsonl"), "dev3_even": L("dev3_even_eval.jsonl")}
out = {}
# harness check: d2 OD EVEN in-session vs phase1b od_d2.jsonl
old = {r["id"]: r for r in L("../../phase1b/od_d2.jsonl")}
new = L("d2_od_even.jsonl"); ag = [old[r["id"].split("#r")[0]]["pred"] == r["pred"] for r in new if "pred" in r]
hc = {"n": len(ag), "argmax_agreement": sum(ag) / len(ag), "pass": sum(ag) / len(ag) >= 0.99}
json.dump(hc, open("harness_check_d4.json", "w"), indent=1); print("harness", hc)
if not hc["pass"]: print("HARNESS_FAIL: abort, no gate"); sys.exit(2)
def mcnemar(b, c):
    n = b + c; k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
for ds, its in items.items():
    a = {r["id"]: r for r in L(f"d4_{ds}.jsonl")}; b = {r["id"]: r for r in L(f"d2_{ds}.jsonl")}
    n = len(its); err = {"d4": sum("error" in a.get(x["id"], {"error": 1}) for x in its), "d2": sum("error" in b.get(x["id"], {"error": 1}) for x in its)}
    if max(err.values()) > 0.005 * n: print("ERROR_RATE_ABORT", ds, err); sys.exit(3)
    ok = lambda R, i: int(R.get(i, {}).get("correct") is True)
    strata = collections.defaultdict(lambda: collections.defaultdict(list)); B = C = 0
    for x in its:
        i = x["id"]; d = ok(a, i) - ok(b, i); B += d == 1; C += d == -1
        g = ("pair", json.dumps(x["state"], sort_keys=True, ensure_ascii=False)) if x["template_id"] in PAIR_T else ("item", i)
        strata[x["template_id"]][g].append(d)
    S = {t: list(gs.values()) for t, gs in strata.items()}
    gen = random.Random(0); boot = []
    for _ in range(10000):
        boot.append(sum(sum(sum(grp) for grp in gen.choices(v, k=len(v))) for v in S.values()) / n)
    boot.sort()
    acc3 = sum(ok(a, x["id"]) for x in its) / n; acc2 = sum(ok(b, x["id"]) for x in its) / n
    out[ds] = {"n": n, "acc_d3": acc3, "acc_d2": acc2, "diff_pp": 100 * (acc3 - acc2), "ci95_pp": [100 * boot[249], 100 * boot[9749]],
               "errors": err, "mcnemar_p": mcnemar(B, C), "d4_only_correct": B, "d2_only_correct": C,
               "pair_groups": sum(1 for t in S for g in S[t] if len(g) > 1),
               "per_stratum_n": {t: sum(len(g) for g in v) for t, v in S.items()},
               "method": "template-stratified paired bootstrap 10000 seed 0, percentile; " + (
                   "pair groups reconstructed by (template, canonical state); perturb_pair partners not in EVEN (partially verified)" if ds == "od_even" else "no pair templates")}
json.dump(out, open("bootstrap_d4.json", "w"), indent=1)
lb = [out[d]["ci95_pp"][0] for d in out]
v = "PASS" if min(lb) >= 6 else ("PASS-12B-only" if min(lb) >= 3 else "STOP")
dec = {"verdict": v, "ci_lower_pp": dict(zip(out, lb)), "rule": "both>=+6 PASS; both>=+3 & one<+6 PASS-12B-only; any<+3 STOP"}
json.dump(dec, open("decision_d4.json", "w"), indent=1); print(json.dumps(out, indent=1)); print(dec)
