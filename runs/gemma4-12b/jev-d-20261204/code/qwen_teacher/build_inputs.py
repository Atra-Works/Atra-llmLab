"""Build the M1 full-run inputs (local, deterministic) into qwen_teacher/inputs/ + MANIFEST.md.
  stage1_pool.jsonl     pool (teacher_all + P3 + Phase-B), dedup by id, minus CAP-200           m1_mode=decision  K=2
  stage1_dset.jsonl     train/m1b/dset.jsonl                                                       m1_mode=decision  K=2
  programs_pset.jsonl   train/m1b/pset.jsonl + pool computation families (P3 + B_COMPUTE), no inj, no CAP-200
                                                                                                   m1_mode=program   K=4
  ja_queue.jsonl        10 % of P and D (m1b), stratified by meta.source, seed 0                  translate -> then run in its origin mode
usage: python build_inputs.py
"""
import collections, hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TRAIN = os.path.dirname(HERE); OUT = os.path.join(HERE, "inputs")
sys.path.insert(0, os.path.join(TRAIN, "codegen"))
import pool as PL  # noqa: E402  (B_COMPUTE, eval-file guard)

POOL = [f"{TRAIN}/runs/jev/d-20261204/teacher_all.jsonl", f"{TRAIN}/runs/jev/p3t/p3_all.jsonl", f"{TRAIN}/runs/jev/b_clean.jsonl"]
DSET, PSET = f"{TRAIN}/m1b/dset.jsonl", f"{TRAIN}/m1b/pset.jsonl"
DROP = ("cots", "t0", "t_think", "t0_mass", "mass", "think_tokens", "sec", "truncated")
K = {"stage1_pool.jsonl": 2, "stage1_dset.jsonl": 2, "programs_pset.jsonl": 4, "ja_queue.jsonl": None}


def read(path, src=None):
    PL._check_path(path)
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        for k in DROP: r.pop(k, None)
        r["_src"] = src or os.path.basename(path).split(".")[0]
        yield r


def fam(r): return r.get("template_id") or r.get("template") or "?"
def source(r): return (r.get("meta") or {}).get("source") or r["_src"]
def is_inj(f): return "inj" in f.split(".")


def main():
    os.makedirs(OUT, exist_ok=True)
    cap = set(json.load(open(f"{TRAIN}/codegen/cap200_ids.json"))["ids"])
    seen, pool, stats = set(), [], collections.Counter()
    for p in POOL:
        for r in read(p):
            if r["id"] in seen: stats["pool_dup"] += 1; continue
            seen.add(r["id"])
            if r["id"] in cap: stats["pool_cap200"] += 1; continue
            pool.append(dict(r, m1_mode="decision"))
    dset = [dict(r, m1_mode="decision") for r in read(DSET, "m1b_dset")]
    pfam = [dict(r, m1_mode="program") for r in pool
            if (fam(r).startswith("p3.") or fam(r) in PL.B_COMPUTE) and not is_inj(fam(r))]
    pset = []
    for r in list(read(PSET, "m1b_pset")) + pfam:
        if is_inj(fam(r)) or r["id"] in cap: stats["pset_excluded"] += 1; continue
        pset.append(dict(r, m1_mode="program"))
    for name, rows in (("dset", dset), ("pset", pset)):
        ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)), f"dup ids in {name}"
    # ja queue: 10 % of m1b P and D per source (pool items are not mirrored)
    rng = random.Random(0); ja = []
    for rows in (dset, [r for r in pset if r["_src"] == "m1b_pset"]):
        by = collections.defaultdict(list)
        for r in rows: by[source(r)].append(r)
        for s in sorted(by):
            g = sorted(by[s], key=lambda r: r["id"]); rng.shuffle(g); ja += g[: round(0.10 * len(g))]
    files = {"stage1_pool.jsonl": pool, "stage1_dset.jsonl": dset, "programs_pset.jsonl": pset, "ja_queue.jsonl": ja}
    man = ["# M1 full-run inputs (built by build_inputs.py; nothing launched)", "",
           "All files are teacher.py inputs (one item per line; `m1_mode` decides program vs decision per item).", "",
           "| file | items | mode | K | sha256 |", "|---|---|---|---|---|"]
    per_src = {}
    for fn, rows in files.items():
        path = os.path.join(OUT, fn)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        mode = {"stage1_pool.jsonl": "decision", "stage1_dset.jsonl": "decision", "programs_pset.jsonl": "program",
                "ja_queue.jsonl": "translate -> origin mode (`.ja` ids)"}[fn]
        man.append(f"| {fn} | {len(rows):,} | {mode} | {K[fn] or 'origin (2 D / 4 P)'} | `{sha}` |")
        per_src[fn] = collections.Counter(source(r) for r in rows)
    man += ["", f"Pool: {stats['pool_dup']} duplicate ids dropped, {stats['pool_cap200']} CAP-200 ids excluded. "
            f"P-set: {stats['pset_excluded']} inj/CAP-200 excluded. Pool computation families ({len(pfam)} items) appear in BOTH "
            "stage1_pool (decision, K=2) and programs_pset (program, K=4); outputs are separate files.", "",
            "## Counts per source", ""]
    for fn, c in per_src.items():
        man.append(f"- **{fn}**: " + ", ".join(f"{k} {v:,}" for k, v in sorted(c.items())))
    man += ["", "## Shard plan (instance i of N runs every file with `--shard i/N`; item-samples per instance)", "",
            "| N | pool items | D items | P items | ja items | item-samples (K-weighted, ja excluded) |", "|---|---|---|---|---|---|"]
    tot = len(pool) * 2 + len(dset) * 2 + len(pset) * 4
    for n in range(1, 8):
        c = lambda x: -(-x // n)
        man.append(f"| {n} | {c(len(pool)):,} | {c(len(dset)):,} | {c(len(pset)):,} | {c(len(ja)):,} | {c(tot):,} |")
    man += ["", "Commands per instance i (on the box):", "```",
            "python teacher.py run --data inputs/programs_pset.jsonl --out pset_$i.jsonl --k 4 --shard $i/$N",
            "python teacher.py run --data inputs/stage1_pool.jsonl  --out pool_$i.jsonl --k 2 --shard $i/$N",
            "python teacher.py run --data inputs/stage1_dset.jsonl  --out dset_$i.jsonl --k 2 --shard $i/$N",
            "python teacher.py translate --data inputs/ja_queue.jsonl --out ja_tr_$i.jsonl --out-items ja_items_$i.jsonl --shard $i/$N",
            "python teacher.py run --data ja_items_$i.jsonl --out ja_$i.jsonl --k 2   # program-mode ja items re-verified by A1/A2; K=4 for P",
            "```", "",
            "## Drop order if the $60 cap binds (PLAN_M1 §6/§8 B3)", "",
            f"1. ja mirror (ja_queue, {len(ja):,} items) — dropped first (run last).",
            f"2. NuminaMath-TIR in programs_pset ({per_src['programs_pset.jsonl'].get('numina_tir', 0):,} items).",
            f"3. D-set size (stage1_dset, {len(dset):,} items) — truncate from the end of a seeded shuffle per source.", ""]
    open(os.path.join(OUT, "MANIFEST.md"), "w").write("\n".join(man))
    print("\n".join(man[:12]))


if __name__ == "__main__":
    main()
