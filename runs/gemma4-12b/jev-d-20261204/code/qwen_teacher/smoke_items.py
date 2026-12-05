"""Mixed item list for smoke (20) / pilot (500): m1b items when they exist (--m1b globs), else pool only
(teacher_all + P3). Deterministic (seed 0); stratified over source x block x question type. Never reads eval files.
usage: python smoke_items.py --out items.jsonl --n 20 [--m1b 'path/*.jsonl' ...]
"""
import argparse, collections, glob, json, os, random, re

TRAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOL = [f"{TRAIN}/runs/jev/d-20261204/teacher_all.jsonl", f"{TRAIN}/runs/jev/p3t/p3_all.jsonl"]
FORBIDDEN = re.compile(r"(_eval\.jsonl$|/dev3|/dev2|/od_|/phase3/|odd|/tmp/jevb)", re.I)
DROP = ("cots", "t0", "t_think", "t0_mass", "mass", "think_tokens", "sec", "truncated")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--m1b", nargs="*", default=[f"{TRAIN}/m1b/dset.jsonl", f"{TRAIN}/m1b/pset.jsonl"]); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = [f for g in a.m1b for f in sorted(glob.glob(g))] + POOL
    strata = collections.defaultdict(list)
    for f in files:
        if FORBIDDEN.search(f):
            raise SystemExit(f"refusing eval file {f}")
        src = os.path.basename(f).split(".")[0]
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for k in DROP: r.pop(k, None)
            r["_src"] = src
            strata[(src, r.get("block"), r["question"].get("type", "choice"))].append(r)
    rng = random.Random(a.seed)
    keys = sorted(strata, key=str)
    for k in keys: rng.shuffle(strata[k])
    out, i = [], 0
    while len(out) < a.n and any(strata[k] for k in keys):  # round robin over strata
        k = keys[i % len(keys)]; i += 1
        if strata[k]: out.append(strata[k].pop())
    with open(a.out, "w") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} items from {len(keys)} strata ->", a.out, dict(collections.Counter(r["_src"] for r in out)))


if __name__ == "__main__":
    main()
