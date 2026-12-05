"""Stage 5+6: build P-set and D-set in the pool item shape (gen_p3/build_p3.py), run gate G-T6 (options-only baseline per source and
type), regenerate a failing source's conversion ONCE (variant 1 = generator change only, same items), then EXCLUDE sources still failing.
Conversions (all deterministic from SEED):
  choice : gold + 3-4 near-miss distractors on an arithmetic grid gold+(i-j)*d, j uniform (gold's rank among options uniform), d a "nice"
           step at >= the gold's precision; native MC sources (AQuA/MathQA in the MC bucket) keep their own options; gold POSITION
           balanced by cycling per source; remaining options shuffled.
  noul   : "Is the answer {at least|more than|at most|less than} T?"; label 50/50 per source (alternating), T = gold*(1 -/+ delta) with the
           SAME delta distribution on both sides (symmetric), rounded to 2 significant figures.
  score  : 5 contiguous bands of width w, gold band cycled 0..4 (balanced), gold placed uniformly inside its band.
P-set items carry the same decision conversion (so prompt.py renders them) plus meta.gold_value for program verification.
Japanese mirror NOT built: 10 % slots reserved (counted in REPORT)."""
import collections, datetime as dt, hashlib, json, math, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_num, fmt, read_jsonl, write_jsonl, HERE
import gate_t6

SEED = 11_026_120_400
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
FIN = {"finqa", "convfinqa", "tatqa"}
LIC = {"gsm8k": "MIT", "mathqa": "Apache-2.0", "aqua": "Apache-2.0", "numina_tir": "Apache-2.0", "finqa": "MIT/CC-BY-4.0", "convfinqa": "MIT",
       "tatqa": "CC-BY-4.0", "own_dates": "own"}
# P-set quotas (en 27,000 + 3,000 ja slot)
P_Q = {"numina_tir": 8000, "gsm8k": 6500, "mathqa": 4500, "finqa": 1800, "convfinqa": 1000, "tatqa": 1700,
       "dm_arith": 600, "dm_units": 600, "dm_prob": 600, "dm_time": 400, "own_dates": 1300}
# D-set: (bucket, source, n, mode)  mode: conv = thirds choice/noul/score ; mc = native options ; pick/bool per kind
D_Q = [("table_finance", "tatqa", 4000, "conv"), ("table_finance", "finqa", 3500, "conv"), ("table_finance", "convfinqa", 2500, "conv"),
       ("word_problems", "gsm8k", 4000, "conv"), ("word_problems", "mathqa", 3000, "conv"), ("word_problems", "aqua", 3000, "conv"),
       ("multiple_choice", "aqua", 3500, "mc"), ("multiple_choice", "mathqa", 2500, "mc"),
       ("dates_time", "own_dates", 2600, "conv"), ("dates_time", "dm_time", 1400, "conv"),
       ("units_thresholds", "dm_units", 2600, "conv"), ("units_thresholds", "dm_compare", 900, "conv"), ("units_thresholds", "dm_arith", 500, "conv"),
       ("probability", "dm_prob", 1400, "conv"), ("probability", "mathqa", 600, "conv")]
JA_SLOT = {"P": 3000, "D": 4000}


def nice(x, floor):
    """Largest 'nice' number (1,2,2.5,5 x 10^k) <= x, but >= floor."""
    if x <= floor: return floor
    e = math.floor(math.log10(x)); best = floor
    for m in (1, 2, 2.5, 5, 10):
        v = m * 10 ** e
        if v <= x: best = max(best, v)
    return best


def ndec(x):
    s = f"{x:.10f}".rstrip("0"); return len(s.split(".")[1]) if "." in s else 0


def sig2(x):
    if x == 0: return 0.0
    e = math.floor(math.log10(abs(x))) - 1; return round(x / 10 ** e) * 10 ** e


class Conv:
    def __init__(self, src, variant):
        self.src, self.variant = src, variant; self.pos = collections.Counter(); self.k = collections.Counter()
        self.rng = random.Random(f"{SEED}-{src}-{variant}")

    def slot(self, key, n):
        p = self.pos[(key, n)] % n; self.pos[(key, n)] += 1; return p

    def place(self, gold, others, n):
        others = others[:]; self.rng.shuffle(others); p = self.slot("choice", n)
        return others[:p] + [gold] + others[p:n - 1], p

    def num_choice(self, r):
        if self.variant == 1:
            res = self.geo_choice(r)
            if res is not None: return res
        g, dec, u = r["gold"], r["dec"], r.get("unit", "")
        n = self.rng.choice([4, 5]); floor = 10 ** -min(dec, 4)
        if self.variant == 1:  # variant 1: step drawn from a wider log-uniform range, and gold rank uniform with offsets also uniform
            d = nice(max(abs(g), floor) * math.exp(self.rng.uniform(math.log(0.02), math.log(0.5))), floor)
        else:
            d = nice(max(abs(g), floor) * self.rng.uniform(0.04, 0.25), floor)
        j = self.rng.randrange(n)
        if g >= 0:
            while d > floor and g - j * d < 0: d = nice(d / 2.01, floor)
            if g - j * d < 0: j = min(j, int(g // d))
        vals = [g + (i - j) * d for i in range(n)]
        dd = max(ndec(d), min(dec, 4)); txt = [fmt(v, dd) + u for v in vals]
        if len(set(txt)) < n: return None
        return self.place(txt[j], txt[:j] + txt[j + 1:], n)

    @staticmethod
    def quantum(g, dec):
        if dec > 0 or g != int(g): return 10 ** -min(dec, 4)
        a = abs(int(g)); q = 1
        while a and a % (q * 10) == 0: q *= 10
        if a and q * 5 <= a and a % (q * 5) == 0: q *= 5
        return q

    def geo_choice(self, r):
        """variant 1: g * ratio^(i-j), ratio ~ U(1.08, 1.6), every value rounded to the gold's own quantum (same roundness)."""
        g, dec, u = r["gold"], r["dec"], r.get("unit", "")
        if g <= 0: return None
        n = self.rng.choice([4, 5]); j = self.rng.randrange(n); q = self.quantum(g, dec)
        for _ in range(10):
            ratio = self.rng.uniform(1.08, 1.6)
            vals = [g if i == j else round(g * ratio ** (i - j) / q) * q for i in range(n)]
            dd = max(0, ndec(q)) if q < 1 else 0; txt = [fmt(v, dd) + u for v in vals]
            if len(set(txt)) == n and min(vals) > 0: return self.place(txt[j], txt[:j] + txt[j + 1:], n)
        return None

    def choice_q(self, r):
        k = r.get("kind", "num")
        if k == "clock":
            t = dt.datetime.strptime(r["gold_str"], "%I:%M %p"); n = self.rng.choice([4, 5]); d = self.rng.choice([5, 10, 15, 20, 30, 60]); j = self.rng.randrange(n)
            vals = [(t + dt.timedelta(minutes=(i - j) * d)).strftime("%-I:%M %p") for i in range(n)]
            return self.place(vals[j], vals[:j] + vals[j + 1:], n)
        if k == "date":
            t = dt.date.fromisoformat(r["extra"]["iso"]); st = r["extra"]["style"]; n = self.rng.choice([4, 5]); d = self.rng.choice([1, 2, 3, 7, 14, 30]); j = self.rng.randrange(n)
            f = lambda x: [f"{MON[x.month-1]} {x.day}, {x.year}", x.isoformat(), f"{x.day} {MON[x.month-1]} {x.year}"][st]
            vals = [f(t + dt.timedelta(days=(i - j) * d)) for i in range(n)]
            return self.place(vals[j], vals[:j] + vals[j + 1:], n)
        if k == "weekday":
            o = [w for w in WD if w != r["gold_str"]]; self.rng.shuffle(o); n = 5
            return self.place(r["gold_str"], o[:4], n)
        if k == "pick":
            c = [x for x in r["extra"]["cands"] if x != r["gold_str"]]; n = len(c) + 1
            if n > 6: return None
            return self.place(r["gold_str"], c, n)
        return self.num_choice(r)

    def noul_q(self, r):
        g, dec, u = r["gold"], r["dec"], r.get("unit", "")
        want_yes = self.k["noul"] % 2 == 0; self.k["noul"] += 1
        if r.get("kind") == "date":
            t = dt.date.fromisoformat(r["extra"]["iso"]); off = self.rng.randint(1, 45); before = self.rng.random() < .5
            # "on or before X": yes iff t <= X
            x = t + dt.timedelta(days=off if want_yes == before else -off)
            if not before: x = t - dt.timedelta(days=off) if want_yes else t + dt.timedelta(days=off)
            st = r["extra"]["style"]; f = lambda x: [f"{MON[x.month-1]} {x.day}, {x.year}", x.isoformat(), f"{x.day} {MON[x.month-1]} {x.year}"][st]
            return f"Is the resulting date {'on or before' if before else 'on or after'} {f(x)}?", "yes" if want_yes else "no"
        comp = self.rng.choice(["at least", "more than", "at most", "less than"])
        up = comp in ("at least", "more than")  # yes iff g >= / > T
        below = want_yes == up  # T must lie below g
        delta = self.rng.uniform(0.03, 0.6) if self.variant == 0 else math.exp(self.rng.uniform(math.log(0.02), math.log(0.8)))
        base = max(abs(g), 10 ** -min(dec, 4))
        T = g - delta * base if below else g + delta * base
        T = sig2(T) if self.variant == 0 else round(T, max(0, min(dec, 4)))
        if (T < g) != below or T == g: T = g - delta * base if below else g + delta * base; T = round(T, 4)
        if (T < g) != below or T == g: return None
        return f"Is the answer {comp} {fmt(T, max(ndec(T), 0))}{u}?", "yes" if want_yes else "no"

    def score_q(self, r):
        g, dec, u = r["gold"], r["dec"], r.get("unit", "")
        floor = 10 ** -min(dec, 4)
        b = self.slot("score", 5)
        if self.variant == 1 and g > 0:
            return self.geo_score(g, dec, u, b)
        for _ in range(20):
            uu = self.rng.random(); w = nice(max(abs(g), floor) * self.rng.uniform(0.05, 0.3), floor)
            if g > 0 and b >= 1:
                wmax = g / (b - 1 + uu + 1e-6)
                if w > wmax: w = nice(wmax * 0.99, floor)
            L = g - uu * w; gr = w / 5 if w / 5 >= floor else w
            L = math.floor(L / gr) * gr
            if g >= L + w: L += gr
            if not (L <= g < L + w): continue
            E = [L - b * w + i * w for i in range(1, 5)]
            if g > 0 and E[0] <= 0: continue
            dd = max(ndec(w), ndec(gr), min(dec, 4)); e = [fmt(x, dd) + u for x in E]
            if len(set(e)) < 4: continue
            crit = [f"below {e[0]}"] + [f"{e[i]} to under {e[i+1]}" for i in range(3)] + [f"{e[3]} or more"]
            return crit, b
        return None


def _geo_score(self, g, dec, u, b):
    """variant 1: geometric bands E_i = A*ratio^i (positive for positive gold, no b-dependent width), gold at a uniform log-position
    inside band b; edges rounded to 2 significant figures."""
    for _ in range(20):
        ratio = self.rng.choice([1.25, 1.5, 2.0]); uu = self.rng.uniform(0.05, 0.95)
        E1 = g / ratio ** (b - 1 + uu)  # band b spans [E_b, E_{b+1}) with E_k = E1*ratio^(k-1)
        E = [sig2(E1 * ratio ** i) for i in range(4)]
        lo = E[b - 1] if b >= 1 else -math.inf; hi = E[b] if b <= 3 else math.inf
        if not (lo <= g < hi) or len(set(E)) < 4: continue
        dd = max(max(ndec(x) for x in E), 0); e = [fmt(x, min(dd, 6)) + u for x in E]
        if len(set(e)) < 4: continue
        return [f"below {e[0]}"] + [f"{e[i]} to under {e[i+1]}" for i in range(3)] + [f"{e[3]} or more"], b
    return None


Conv.geo_score = _geo_score


def to_item(r, conv, typ, setname, bucket):
    st = (r["state"] + "\n\nQuestion: " + r["q"]) if r.get("state") else r["q"]
    if typ == "mc":
        o = r["options"]; g = o[r["gold_letter"]]; others = [x for i, x in enumerate(o) if i != r["gold_letter"]]
        if len(set(o)) < 5: return None
        if conv.variant == 1 and r["gold"] is not None:  # variant 1: replace native options with grid distractors
            res = conv.num_choice(r)
            if res is None: return None
            opts, p = res
        else:
            opts, p = conv.place(g, others, 5)
        q = {"type": "choice", "instructions": "Which option is the correct answer to the problem?", "criteria": {f"opt{i}": v for i, v in enumerate(opts)}}
        exp = f"opt{p}"; gi = p
    elif typ == "choice":
        res = conv.choice_q(r)
        if res is None: return None
        opts, p = res
        q = {"type": "choice", "instructions": "Which option is the correct answer to the problem?", "criteria": {f"opt{i}": v for i, v in enumerate(opts)}}
        exp = f"opt{p}"; gi = p
    elif typ == "noul":
        if r.get("kind") == "bool":
            q = {"type": "noul", "instructions": "Is the statement in the problem true?", "criteria": None}; exp = r["gold_str"]
        else:
            res = conv.noul_q(r)
            if res is None: return None
            q = {"type": "noul", "instructions": res[0], "criteria": None}; exp = res[1]
        gi = 0 if exp == "yes" else 1
    else:
        res = conv.score_q(r)
        if res is None: return None
        q = {"type": "score", "instructions": "Which range contains the answer to the problem?", "criteria": res[0]}; exp = str(res[1]); gi = res[1]
    h = hashlib.sha1(f"{r['sid']}|{setname}|{typ}".encode()).hexdigest()[:10]
    return {"id": f"m1b.{r['src']}.{q['type']}-{h}", "template_id": f"m1b.{r['src']}.{q['type']}", "block": "external" if r["src"] in LIC and r["src"] != "own_dates" else "generated",
            "axis": f"m1b_{bucket}", "lang": "en", "difficulty": "medium", "state": st, "question": q, "expected": exp, "label_source": "dataset" if r["src"] in LIC and r["src"] != "own_dates" else "code",
            "meta": {"core_state": st, "source": r["src"], "license": r["license"], "sid": r["sid"], "doc": r.get("doc"), "gold_value": r["gold"], "gold_str": r["gold_str"],
                     "unit": r.get("unit", ""), "conv_variant": conv.variant, "set": setname, "category": r.get("category")},
            "gold_index": gi, "skill_bucket": f"m1b_{bucket}", "bucket": f"m1b_{bucket}", "split": f"m1b_{setname.lower()}"}


def types_for(r, mode):
    if mode == "mc": return ["mc"]
    k = r.get("kind", "num")
    return {"clock": ["choice"], "weekday": ["choice"], "pick": ["choice"], "bool": ["noul"], "date": ["choice", "noul"]}.get(k, ["choice", "noul", "score"])


def build_source(src, items, variant, usedD):
    """Returns (P items, D items) for one source."""
    rng = random.Random(f"{SEED}-{src}-sample")
    pool = [r for r in items if r["src"] == src]; rng.shuffle(pool)
    conv = Conv(src, variant); P, D = [], []
    # D first (disjoint within D across buckets)
    taken = set()
    for bucket, s, n, mode in D_Q:
        if s != src: continue
        cand = [r for r in pool if r["sid"] not in taken]
        if mode == "mc": cand = [r for r in cand if r.get("options")]
        elif bucket == "probability" and src == "mathqa": cand = [r for r in cand if r.get("category") == "probability" and r["gold"] is not None]
        elif src == "mathqa" and bucket == "word_problems": cand = [r for r in cand if r.get("category") in ("gain", "general") and r["gold"] is not None]
        else: cand = [r for r in cand if r["gold"] is not None or r.get("kind") in ("clock", "date", "weekday", "bool", "pick")]
        if src == "dm_compare":  # balance bool labels by subsampling
            yes = [r for r in cand if r.get("kind") == "bool" and r["gold_str"] == "yes"]; no = [r for r in cand if r.get("kind") == "bool" and r["gold_str"] == "no"]
            m = min(len(yes), len(no)); cand = [r for r in cand if r.get("kind") != "bool"] + yes[:m] + no[:m]; rng.shuffle(cand)
        got = 0; tcount = collections.Counter()
        for r in cand:
            if got >= n: break
            ts = types_for(r, mode); t = min(ts, key=lambda x: tcount[x])  # equal thirds where possible
            it = to_item(r, conv, t, "D", bucket)
            if it is None: continue
            tcount[t] += 1; got += 1; taken.add(r["sid"]); D.append(it)
    if src in P_Q:
        pc = Conv(src + "-P", variant); n = P_Q[src]; got = 0; tcount = collections.Counter()
        bucket = {"numina_tir": "numina", "gsm8k": "word_problems", "mathqa": "word_problems", "dm_prob": "probability", "dm_time": "dates_time", "own_dates": "dates_time",
                  "dm_units": "units_thresholds", "dm_arith": "units_thresholds"}.get(src, "table_finance")
        for r in pool:
            if got >= n: break
            if r["gold"] is None and r.get("kind") not in ("clock", "date"): continue
            ts = types_for(r, "conv"); t = min(ts, key=lambda x: tcount[x]); it = to_item(r, pc, t, "P", bucket)
            if it is None: continue
            tcount[t] += 1; got += 1; P.append(it)
    return P, D


def main():
    items = read_jsonl(f"{HERE}/interm/clean.jsonl")
    srcs = sorted({s for _, s, _, _ in D_Q} | set(P_Q))
    out = {s: build_source(s, items, 0, None) for s in srcs}
    rep = {"round0": {}, "round1": {}, "excluded": []}
    g0 = {s: gate_t6.evaluate(out[s][1]) for s in srcs}; rep["round0"] = g0
    fail = [s for s in srcs if not g0[s]["pass"]]
    for s in fail:
        out[s] = build_source(s, items, 1, None)
        rep["round1"][s] = gate_t6.evaluate(out[s][1])
        if not rep["round1"][s]["pass"]: rep["excluded"].append(s)
    # G-T6 exclusion applies to the decision conversion (D-set). P-set keeps the item + gold for program generation; its decision
    # fields are flagged unusable for stage-1 when the source's conversion was excluded.
    P = [i for s in srcs for i in out[s][0]]
    for i in P: i["meta"]["decision_usable"] = i["meta"]["source"] not in rep["excluded"]
    D = [i for s in srcs if s not in rep["excluded"] for i in out[s][1]]
    write_jsonl(f"{HERE}/pset.jsonl", P); write_jsonl(f"{HERE}/dset.jsonl", D)
    cnt = {"P": dict(collections.Counter(i["meta"]["source"] for i in P)), "D": dict(collections.Counter(i["meta"]["source"] for i in D)),
           "D_bucket": dict(collections.Counter(i["bucket"] for i in D)), "D_type": dict(collections.Counter(i["question"]["type"] for i in D)),
           "D_by_source_type": {f"{a}|{b}": c for (a, b), c in collections.Counter((i["meta"]["source"], i["question"]["type"]) for i in D).items()},
           "D_gold_index": {f"{a}|{b}": c for (a, b), c in sorted(collections.Counter((i["question"]["type"], i["gold_index"]) for i in D).items())},
           "P_type": dict(collections.Counter(i["question"]["type"] for i in P)),
           "P_D_overlap_sids": len({i["meta"]["sid"] for i in P} & {i["meta"]["sid"] for i in D}), "ja_slot": JA_SLOT,
           "n_P": len(P), "n_D": len(D),
           "D_quota_vs_built_pre_exclusion": {f"{b}|{s}": [n, sum(1 for i in out[s][1] if i["bucket"] == "m1b_" + b)] for b, s, n, _ in D_Q},
           "P_quota_vs_built": {s: [n, sum(1 for i in out[s][0])] for s, n in P_Q.items()}}
    json.dump({"gate": rep, "counts": cnt}, open(f"{HERE}/interm/build_summary.json", "w"), indent=1)
    print(json.dumps(cnt, indent=1)); print("fail round0:", fail, "excluded:", rep["excluded"])


if __name__ == "__main__":
    main()
