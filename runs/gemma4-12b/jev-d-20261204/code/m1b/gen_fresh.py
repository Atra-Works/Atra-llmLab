"""Stage 2: fresh items. (a) DeepMind mathematics_dataset (Apache-2.0) modules: arithmetic, measurement (conversion,time),
probability, comparison. (b) Our own date-arithmetic generator (written from scratch with datetime; no Test-of-Time items used).
Output: interm/fresh.jsonl in the raw-item shape (+ kind: num|clock|date|weekday|bool|pick)."""
import collections, datetime as dt, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import parse_num, decimals_of, write_jsonl, HERE
from mathematics_dataset.modules import modules
from mathematics_dataset import generate

OUT = os.path.join(HERE, "interm")
SEED = 9_026_120_400
rows, cnt = [], collections.Counter()


def add(src, sid, q, kind, gold_str, gold=None, extra=None, category=None):
    rows.append(dict(sid=f"{src}:{sid}", src=src, license="Apache-2.0 (generator)" if src.startswith("dm_") else "own (generated)",
                     doc=None, state=None, q=q, gold=gold, gold_str=str(gold_str), dec=decimals_of(gold_str), unit="", options=None,
                     gold_letter=None, category=category, kind=kind, extra=extra or {}))
    cnt[src] += 1


def dm():
    random.seed(SEED); np.random.seed(SEED % 2**31)
    ms = modules.train(generate._make_entropy_fn(0, 1))
    plan = [("arithmetic", "add_sub_multiple", 600, "dm_arith"), ("arithmetic", "mul_div_multiple", 600, "dm_arith"), ("arithmetic", "mixed", 900, "dm_arith"),
            ("measurement", "conversion", 2600, "dm_units"), ("measurement", "time", 1800, "dm_time"),
            ("probability", "swr_p_sequence", 900, "dm_prob"), ("probability", "swr_p_level_set", 900, "dm_prob"),
            ("comparison", "pair", 900, "dm_compare"), ("comparison", "kth_biggest", 500, "dm_compare"), ("comparison", "closest", 500, "dm_compare")]
    seen = set()
    for mod, name, n, src in plan:
        k = tries = 0
        while k < n and tries < n * 5:
            tries += 1
            try: p = ms[mod][name]()
            except Exception: continue
            q, a = str(p.question), str(p.answer)
            if q in seen: continue
            if name == "time":
                kind = "clock" if re.fullmatch(r"\d{1,2}:\d\d (AM|PM)", a) else "num"
                if kind == "num" and parse_num(a) is None: continue
                add(src, f"{name}-{k}", q, kind, a, parse_num(a) if kind == "num" else None, category=name)
            elif name == "pair":
                if a not in ("True", "False"):  # "which is bigger" variants
                    v = parse_num(a)
                    if v is None: continue
                    nums = [x for x in re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", q)]
                    add(src, f"{name}-{k}", q, "pick", a, v, {"cands": nums}, name)
                else:
                    add(src, f"{name}-{k}", q, "bool", "yes" if a == "True" else "no", category=name)
            elif name in ("kth_biggest", "closest"):
                m = re.search(r"in ([^?]+)\?", q) or re.search(r"\(([^)]+)\)", q)
                if not m: continue
                cands = [c.strip() for c in m.group(1).replace(" and ", ", ").split(",") if c.strip()]
                if a not in cands or len(cands) < 3: continue
                add(src, f"{name}-{k}", q, "pick", a, parse_num(a), {"cands": cands}, name)
            else:
                v = parse_num(a)
                if v is None: continue
                if "/" in a:  # fraction answers: ask for 3-decimal rounding
                    q = q + " Give the answer as a decimal rounded to 3 places."; a = f"{v:.3f}"; v = round(v, 3)
                add(src, f"{name}-{k}", q, "num", a, v, category=name)
            seen.add(q); k += 1


MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WHO = ["The contract", "The warranty", "The project", "The lease", "The trial period", "The audit", "The shipment", "The subscription"]


def dstr(d, style):
    return [f"{MON[d.month-1]} {d.day}, {d.year}", d.isoformat(), f"{d.day} {MON[d.month-1]} {d.year}"][style]


def dates(n=3600):
    rng = random.Random(SEED + 7)
    for k in range(n):
        base = dt.date(1990, 1, 1) + dt.timedelta(days=rng.randint(0, 365 * 45)); st = rng.randrange(3); t = rng.randrange(6)
        if t == 0:
            d2 = base + dt.timedelta(days=rng.randint(1, 900))
            add("own_dates", k, f"How many days are there from {dstr(base, st)} to {dstr(d2, st)} (count the end date but not the start date)?",
                "num", str((d2 - base).days), float((d2 - base).days), category="days_between")
        elif t == 1:
            n_ = rng.randint(5, 400); w = rng.choice(WHO)
            add("own_dates", k, f"{w} starts on {dstr(base, st)} and lasts {n_} days. On what date is its last day, if the start date is day 1?",
                "date", dstr(base + dt.timedelta(days=n_ - 1), st), extra={"iso": (base + dt.timedelta(days=n_ - 1)).isoformat(), "style": st}, category="end_date")
        elif t == 2:
            n_ = rng.randint(1, 1000)
            add("own_dates", k, f"What day of the week is {n_} days after {WD[base.weekday()]}, {dstr(base, st)}?",
                "weekday", WD[(base + dt.timedelta(days=n_)).weekday()], category="weekday")
        elif t == 3:
            m = rng.randint(1, 30); d2 = base
            y, mo = divmod(base.month - 1 + m, 12); y += base.year
            import calendar
            day = min(base.day, calendar.monthrange(y, mo + 1)[1]); d2 = dt.date(y, mo + 1, day)
            add("own_dates", k, f"An invoice dated {dstr(base, st)} is due {m} calendar months later (if that month is shorter, use its last day). What is the due date?",
                "date", dstr(d2, st), extra={"iso": d2.isoformat(), "style": st}, category="add_months")
        elif t == 4:
            age_on = base + dt.timedelta(days=rng.randint(365 * 5, 365 * 80))
            yrs = age_on.year - base.year - ((age_on.month, age_on.day) < (base.month, base.day))
            add("own_dates", k, f"Someone born on {dstr(base, st)} — how old (in completed years) are they on {dstr(age_on, st)}?",
                "num", str(yrs), float(yrs), category="age")
        else:
            h1, m1 = rng.randint(0, 23), rng.choice(range(0, 60, 5)); dur = rng.randint(20, 60 * 30)
            s = dt.datetime(base.year, base.month, base.day, h1, m1); e = s + dt.timedelta(minutes=dur)
            add("own_dates", k, f"A job started at {s:%H:%M} on {dstr(base, st)} and finished at {e:%H:%M} on {dstr(e.date(), st)}. How many minutes did it run?",
                "num", str(dur), float(dur), category="duration_min")


dm(); dates()
write_jsonl(f"{OUT}/fresh.jsonl", rows)
print(dict(cnt), collections.Counter((r["src"], r["kind"]) for r in rows))
json.dump(dict(cnt), open(f"{OUT}/fresh_counts.json", "w"))
