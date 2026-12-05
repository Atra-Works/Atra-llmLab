"""Root-cause check for choice conversions: the gold option's text must parse to gold_value (rel tol 0.5 %, abs 1e-9).
Fails = grid distractors rendered with the gold string's decimals (fractions/percent → dec 0 → rounded gold). Outputs counts per source/kind."""
import json, collections, sys
from common import parse_num
def M(x): return x if isinstance(x, dict) else eval(x)
bad = collections.Counter(); n = collections.Counter(); bad_ids = []
for l in open(sys.argv[1]):
    r = json.loads(l); m = M(r["meta"]); q = M(r["question"])
    if q["type"] != "choice" or m.get("gold_value") is None: continue
    s = m["source"]; n[s] += 1; g = float(m["gold_value"]); t = q["criteria"][r["expected"]]; v = parse_num(t)
    ok = v is not None and abs(v - g) <= max(1e-9, 5e-3 * abs(g))
    if not ok and m.get("gold_str") and str(t).strip() == str(m["gold_str"]).strip(): ok = True  # native option identical to dataset gold
    if not ok: bad[s] += 1; bad_ids.append(r["id"])
print("choice items", dict(n)); print("gold option != gold value", dict(bad))
json.dump(bad_ids, open(sys.argv[2], "w"))
