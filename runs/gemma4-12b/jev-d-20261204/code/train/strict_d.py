"""PLAN_V5 §1e strict criterion (pre-registered 11:50 JST before any d3 output): d3 1-token vs base thinking (budget 768) on EVEN sets.
STRICT PASS iff both sets: (a) acc(d3) - acc(think) template-stratified paired bootstrap 10k seed 0 95% CI lb >= -1.0 pp, and
(b) coverage P(d3 correct | think correct) >= 95.0%. Also reports d2 for reference where available. Writes strict_result.json."""
import json, random, collections
def L(p): return [json.loads(l) for l in open(p)]
def boot(tpl, diff, seed=0, R=10000):
    st = collections.defaultdict(list)
    for t, d in zip(tpl, diff): st[t].append(d)
    g = random.Random(seed); n = len(diff); bs = sorted(sum(sum(g.choices(v, k=len(v))) for v in st.values()) / n for _ in range(R))
    return [100 * bs[int(0.025 * R)], 100 * bs[int(0.975 * R) - 1]]
def cov_ci(hits, seed=0, R=10000):
    g = random.Random(seed); n = len(hits); bs = sorted(sum(g.choices(hits, k=n)) / n for _ in range(R)); return [100 * bs[int(0.025 * R)], 100 * bs[int(0.975 * R) - 1]]
res = {}
for ds in ("od_even", "dev3_even"):
    its = L(f"{ds}_eval.jsonl"); th = {r["id"]: r for r in L(f"think_{ds}.jsonl")}; d3 = {r["id"]: r for r in L(f"d3_{ds}.jsonl")}
    d2 = {r["id"]: r for r in L(f"d2_{ds}.jsonl")}
    tpl, a3, at, a2 = [], [], [], []
    for x in its:
        i = x["id"]; tpl.append(x["template_id"]); a3.append(int(d3.get(i, {}).get("correct") is True)); at.append(int(th.get(i, {}).get("correct") is True)); a2.append(int(d2.get(i, {}).get("correct") is True))
    n = len(its); tc = [k for k in range(n) if at[k]]; cov = [a3[k] for k in tc]; cov2 = [a2[k] for k in tc]
    miss = collections.Counter(tpl[k] for k in tc if not a3[k])
    ci = boot(tpl, [a3[k] - at[k] for k in range(n)])
    r = {"n": n, "acc_think": 100 * sum(at) / n, "acc_d3_1tok": 100 * sum(a3) / n, "acc_d2_1tok": 100 * sum(a2) / n,
         "diff_d3_minus_think_pp": 100 * (sum(a3) - sum(at)) / n, "diff_ci95_pp": ci,
         "coverage_d3_given_think_correct": 100 * sum(cov) / len(cov), "coverage_ci95": cov_ci(cov), "coverage_d2_given_think_correct": 100 * sum(cov2) / len(cov2),
         "think_correct_d3_wrong": len(tc) - sum(cov), "d3_correct_think_wrong": sum(1 for k in range(n) if a3[k] and not at[k]),
         "think_correct_d3_wrong_by_template": dict(miss.most_common()),
         "missing": {"d3": sum(i["id"] not in d3 for i in its), "think": sum(i["id"] not in th for i in its)}}
    r["pass_a"] = ci[0] >= -1.0; r["pass_b"] = r["coverage_d3_given_think_correct"] >= 95.0; res[ds] = r
res["STRICT"] = "PASS" if all(res[d]["pass_a"] and res[d]["pass_b"] for d in ("od_even", "dev3_even")) else "FAIL"
json.dump(res, open("strict_result.json", "w"), indent=1)
print(json.dumps({d: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[d].items() if k != "think_correct_d3_wrong_by_template"} for d in ("od_even", "dev3_even")}, indent=1)); print("STRICT", res["STRICT"])
