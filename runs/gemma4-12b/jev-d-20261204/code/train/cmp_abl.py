"""Aggregate-only comparison d3 vs ablations (argmax acc, board-rule yes/no, per #options, paired bootstrap vs d3)."""
import json, random, sys
M = ["d3", "abl-a1", "abl-a2"]; out = {}
def L(p): return {r["id"]: r for r in map(json.loads, open(p))}
for ds in ["od_even", "dev3_even", "p3_heldout"]:
    R = {m: L(f"{m}_{ds}.jsonl") for m in M}; ids = sorted(set.intersection(*[set(R[m]) for m in M])); o = {"n": len(ids)}
    for m in M:
        c = [R[m][i]["correct"] for i in ids]; o[m] = round(100 * sum(c) / len(c), 2)
        yn = [R[m][i] for i in ids if len(R[m][i]["probs"]) == 2]
        if yn: o[m + "_yn_board"] = round(100 * sum(r["correct"] and max(r["probs"]) >= 0.8 for r in yn) / len(yn), 1); o[m + "_yn_band"] = round(100 * sum(max(r["probs"]) < 0.8 for r in yn) / len(yn), 1)
        for k in (4, 5):
            s = [R[m][i]["correct"] for i in ids if len(R[m][i]["probs"]) == k]
            if s: o[f"{m}_k{k}"] = round(100 * sum(s) / len(s), 1)
    for m in M[1:]:
        d = [R[m][i]["correct"] - R["d3"][i]["correct"] for i in ids]; random.seed(0)
        bs = sorted(sum(random.choice(d) for _ in d) / len(d) * 100 for _ in range(2000))
        o[m + "_vs_d3"] = [round(sum(d) / len(d) * 100, 2), round(bs[50], 2), round(bs[1949], 2)]
    out[ds] = o
json.dump(out, open("cmp_abl.json", "w"), indent=1); print(json.dumps(out, indent=1))
