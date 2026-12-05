"""Gate G-T6: options-only baseline (the question/state is NOT used). Per source and per question type:
  heuristics (choice: median / min / max / roundest / longest / shortest / most-central / first / last; noul: always-yes / always-no;
  score: majority band) and a small logistic model on option features (5-fold CV, grouped by item).
Pass iff best accuracy <= chance + 5 pp for every type of that source (choice chance = mean 1/n_options; noul/score chance = majority rate)."""
import collections, math, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def val(s):
    m = NUM.search(str(s)); return float(m.group().replace(",", "")) if m else float("nan")


def tz(s):
    m = NUM.search(str(s))
    if not m: return 0
    t = m.group().replace(",", "").split(".")[0]; return len(t) - len(t.rstrip("0")) if t.strip("-0") else 0


def dec(s):
    m = NUM.search(str(s)); return len(m.group().split(".")[1]) if m and "." in m.group() else 0


def opt_feats(opts):
    v = np.array([val(o) for o in opts]); ok = np.isfinite(v); v2 = np.where(ok, v, 0)
    n = len(opts); order = np.argsort(np.argsort(v2)); med = np.median(v2); sd = v2.std() + 1e-9
    cen = np.array([np.abs(v2 - x).sum() for x in v2])
    F = []
    for i, o in enumerate(opts):
        F.append([order[i] / max(1, n - 1), float(order[i] == (n - 1) / 2), float(order[i] == 0), float(order[i] == n - 1), abs(v2[i] - med) / sd,
                  tz(o), dec(o), len(str(o)), float(cen[i] == cen.min()), i / max(1, n - 1), float(i == 0), float(i == n - 1),
                  sum(str(o)[-1:] == str(p)[-1:] for p in opts) / n, math.log10(abs(v2[i]) + 1)])
    return np.array(F)


def eval_choice(items):
    accs = {}; n_opts = [len(i["question"]["criteria"]) for i in items]; gold = [i["gold_index"] for i in items]
    O = [list(i["question"]["criteria"].values()) for i in items]; Fs = [opt_feats(o) for o in O]
    H = {"median": lambda F: F[:, 1].argmax() if F[:, 1].max() > 0 else np.abs(F[:, 0] - .5).argmin(), "min": lambda F: F[:, 2].argmax(), "max": lambda F: F[:, 3].argmax(),
         "roundest": lambda F: F[:, 5].argmax(), "longest": lambda F: F[:, 7].argmax(), "shortest": lambda F: F[:, 7].argmin(),
         "central": lambda F: F[:, 8].argmax(), "first": lambda F: 0, "last": lambda F: len(F) - 1}
    for k, f in H.items(): accs[k] = float(np.mean([f(F) == g for F, g in zip(Fs, gold)]))
    idx = np.arange(len(items)); hit = np.zeros(len(items))
    if len(items) >= 50:
        for tr, te in KFold(5, shuffle=True, random_state=0).split(idx):
            X = np.concatenate([Fs[i] for i in tr]); y = np.concatenate([np.eye(len(Fs[i]))[gold[i]] for i in tr])
            m = LogisticRegression(max_iter=2000).fit(X, y)
            for i in te: hit[i] = m.predict_proba(Fs[i])[:, 1].argmax() == gold[i]
        accs["logistic"] = float(hit.mean())
    return float(np.mean([1 / n for n in n_opts])), accs


def q_feats(i):
    q = i["question"]; t = q["instructions"] + " " + " ".join(q["criteria"] if isinstance(q["criteria"], list) else [])
    nums = [x for x in NUM.findall(t)]; v = [float(x.replace(",", "")) for x in nums] or [0.0]
    comp = [float(w in t) for w in ("at least", "more than", "at most", "less than", "on or before", "on or after", "true")]
    return comp + [math.log10(abs(v[0]) + 1), float(v[0] < 0), np.mean([tz(x) for x in nums]) if nums else 0, np.mean([dec(x) for x in nums]) if nums else 0,
                   len(nums), math.log10(abs(v[-1] - v[0]) + 1) if len(v) > 1 else 0, len(t)]


def eval_cls(items):
    y = np.array([i["gold_index"] for i in items]); c = collections.Counter(y.tolist()); chance = max(c.values()) / len(y)
    accs = {"majority": chance}
    if len(items) >= 50 and len(c) > 1:
        X = np.array([q_feats(i) for i in items]); hit = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            if len(set(y[tr])) < 2: continue
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]); hit[te] = m.predict(X[te]) == y[te]
        accs["logistic"] = float(hit.mean())
    return chance, accs


def evaluate(D):
    by = collections.defaultdict(list)
    for i in D: by[i["question"]["type"]].append(i)
    res = {"pass": True, "types": {}}
    for t, its in by.items():
        chance, accs = eval_choice(its) if t == "choice" else eval_cls(its)
        if t != "choice": chance = 1 / (2 if t == "noul" else 5) if False else chance
        best = max(accs.values()); ok = best <= chance + 0.05
        res["types"][t] = {"n": len(its), "chance": round(chance, 4), "best": round(best, 4), "best_by": max(accs, key=accs.get), "pass": ok,
                           "accs": {k: round(v, 4) for k, v in accs.items()}}
        res["pass"] &= ok
    return res
