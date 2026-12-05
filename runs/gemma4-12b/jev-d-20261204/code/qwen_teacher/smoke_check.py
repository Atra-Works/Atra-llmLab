"""Smoke gates on teacher.py output: grammar compliance 100 % (program samples), thinking present in every sample, option mass.
exit 0 = pass. usage: python smoke_check.py out.jsonl [--min-mass 0.95]"""
import argparse, json, statistics, sys

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--min-mass", type=float, default=0.95); a = ap.parse_args()
recs = [json.loads(l) for l in open(a.out)]
S = [s for r in recs for s in r["samples"]]
progs = [s["program"] for r in recs if r.get("program_item") for s in r["samples"]]
think_ok = sum(bool(s.get("think", "x").strip()) and s["think_tokens"] > 0 for s in S)
full = [p for p in progs if p["grammar_ok"] is not None]
gram = sum(p["grammar_ok"] for p in full)
fb = sum(p["mode"] == "fallback_nothink" for p in progs)
mass = statistics.mean(r["mass_mean"] for r in recs)
res = {"items": len(recs), "samples": len(S), "thinking_present": f"{think_ok}/{len(S)}", "truncated": sum(s["truncated"] for s in S),
       "program_samples": len(progs), "grammar_ok": f"{gram}/{len(full)}", "over_100_tokens": len(progs) - len(full), "fallback_used": fb,
       "plan_none": sum(bool(p.get("none")) for p in progs), "a1_pass": sum(p["a1"] for p in progs),
       "mean_option_mass": round(mass, 4), "min_option_mass": min(s["mass"] for s in S),
       "mean_think_tokens": round(statistics.mean(s["think_tokens"] for s in S), 1),
       "acc_on_gold": round(statistics.mean(r["correct"] for r in recs if r["correct"] is not None), 3)}
fails = []
if not progs: fails.append("no program items in the smoke set")
if gram != len(full): fails.append("grammar compliance < 100%")
if think_ok != len(S): fails.append("thinking missing in some sample")
if mass < a.min_mass: fails.append(f"mean option mass {mass:.3f} < {a.min_mass}")
res["verdict"] = "PASS" if not fails else "FAIL: " + "; ".join(fails)
print(json.dumps(res, indent=1))
sys.exit(0 if not fails else 1)
