"""C1 -> C2: accepted programs (+ "none" examples) -> SFT rows for sft_c.py-style training ({"user", "target"}), and the
acceptance statistics PLAN_CODE C1 requires.

- program rows: user = eval prompt user turn + "\\n\\n" + SUFFIX; target = the accepted sample text "PLAN: ...\\ncode\\nFACTS: ...".
  Up to --max-per-item distinct accepted programs per item (highest re-readout margin first, then fewest tokens).
- none rows: target "PLAN: none" from items flagged none_example by gen_programs; capped so none <= --none-max (30 %) of rows.
- CAP-200 ids (cap200_ids.json) are excluded.
- A4: --placebo-summary must be given and say OK (a LEAKY verdict stops C1: no file is written).
- Stop rule: < 1,000 accepted programs in total -> STOP printed, exit code 2 (rows are still written for inspection).
Stats: guard pass rates; acceptance with / without generator meta; per family (families < 10 % listed); per base-difficulty bin
(quintiles of the no-facts p(gold) over the sampled items).
usage: python build_sft.py --gen 'c1_shard*.jsonl' --out sft_pg1.jsonl --placebo-summary placebo.jsonl.summary.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pool as PL  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _suffix():
    import pformat as F  # loads prompt.py; only the SUFFIX string is needed
    return F.SUFFIX


def rate(a, b):
    return round(a / b, 4) if b else None


def load(globs):
    recs, seen = [], set()
    for path in sorted(set(sum((glob.glob(g) for g in globs), []))):
        for line in open(path):
            r = json.loads(line)
            if "error" in r or r["id"] in seen:
                continue
            seen.add(r["id"]); recs.append(r)
    return recs


def quintile_edges(vals):
    v = sorted(vals)
    if not v:
        return []
    return [v[min(len(v) - 1, int(len(v) * q / 5))] for q in range(1, 5)]


def bin_of(x, edges):
    for i, e in enumerate(edges):
        if x < e:
            return i
    return len(edges)


def stats(recs, a2_strict):
    sampled = [r for r in recs if r.get("skipped") != "easy"]
    S = {"items": len(recs), "skipped_easy": len(recs) - len(sampled), "sampled_items": len(sampled)}
    samples = [s for r in sampled for s in r["samples"] if "error" not in s]
    S["samples"] = len(samples)
    S["sample_errors"] = sum("error" in s for r in sampled for s in r["samples"])
    g = collections.Counter()
    for s in samples:
        g["declined_none"] += bool(s.get("none"))
        g["truncated"] += bool(s.get("truncated"))
        for k in ("g1", "g2", "g3", "g4", "g5", "a1", "a3", "accepted"):
            g[k] += bool(s.get(k))
        g["a2_applies"] += s.get("a2") is not None
        g["a2_pass"] += s.get("a2") is True
        g["a2_strict_pass"] += s.get("a2_strict") is True
    S["guards_per_sample"] = {k: rate(v, len(samples)) for k, v in sorted(g.items())}
    S["a2_pass_given_applies"] = rate(g["a2_pass"], g["a2_applies"])
    S["a2_strict_given_applies"] = rate(g["a2_strict_pass"], g["a2_applies"])
    S["tokens_mean"] = rate(sum(s.get("n_tok") or 0 for s in samples), len(samples))

    def acc_item(r):
        return any(ok(s, a2_strict) for s in r["samples"])

    def block(rs):
        n = len(rs); k = sum(acc_item(r) for r in rs)
        ns = sum(len(r["samples"]) for r in rs); ks = sum(ok(s, a2_strict) for r in rs for s in r["samples"])
        k2 = sum(any(ok(s, True) for s in r["samples"]) for r in rs)
        ks2 = sum(ok(s, True) for r in rs for s in r["samples"])
        return {"items": n, "items_accepted": k, "item_rate": rate(k, n), "sample_rate": rate(ks, ns),
                "item_rate_a2_strict": rate(k2, n), "sample_rate_a2_strict": rate(ks2, ns),
                "none_examples": sum(r.get("none_example", False) for r in rs)}

    S["by_meta"] = {"with_meta(A2)": block([r for r in sampled if r.get("meta_status") == "ok"]),
                    "without_meta": block([r for r in sampled if r.get("meta_status") != "ok"])}
    S["meta_status"] = dict(collections.Counter(r.get("meta_status") for r in sampled))
    fam = collections.defaultdict(list)
    for r in sampled:
        fam[r["family"]].append(r)
    S["by_family"] = {f: block(rs) for f, rs in sorted(fam.items())}
    S["families_below_10pct"] = sorted(f for f, b in S["by_family"].items() if (b["item_rate"] or 0) < 0.10)
    edges = quintile_edges([r["p0_gold"] for r in sampled])
    bins = collections.defaultdict(list)
    for r in sampled:
        bins[bin_of(r["p0_gold"], edges)].append(r)
    S["p0_gold_quintile_edges"] = edges
    S["by_difficulty_bin"] = {f"q{b + 1}": block(bins[b]) for b in sorted(bins)}
    return S


def ok(s, a2_strict):
    return bool(s.get("accepted")) and (not a2_strict or s.get("a2") is None or s.get("a2_strict") is True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--placebo-summary", default="", help="gen_programs placebo summary json (required unless --no-placebo)")
    ap.add_argument("--no-placebo", action="store_true", help="dry runs only")
    ap.add_argument("--max-per-item", type=int, default=2)
    ap.add_argument("--none-max", type=float, default=0.30)
    ap.add_argument("--a2-strict", action="store_true", help="require every fact verified on meta items")
    ap.add_argument("--min-programs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if not a.no_placebo:
        summ = json.load(open(a.placebo_summary))
        if summ.get("verdict") != "OK":
            print(f"A4 placebo verdict {summ.get('verdict')}: acceptance rule leaky -> C1 stops, no SFT file", flush=True)
            sys.exit(3)
    cap = PL.cap200_ids()
    recs = [r for r in load(a.gen) if r["id"] not in cap]
    S = stats(recs, a.a2_strict)
    suffix = _suffix()
    prog_rows, none_rows = [], []
    for r in recs:
        acc = sorted((s for s in r.get("samples", []) if ok(s, a.a2_strict)), key=lambda s: (-s["margin_f"], s.get("n_tok") or 0))
        seen = set()
        for s in acc:
            key = (s["code"], tuple(s["fact_names"]))
            if key in seen:
                continue
            seen.add(key)
            prog_rows.append({"id": r["id"], "family": r["family"], "kind": "program", "user": r["user"] + "\n\n" + suffix,
                              "target": s["text"].rstrip("\n"), "margin_f": s["margin_f"], "p0_gold": r["p0_gold"]})
            if len(seen) >= a.max_per_item:
                break
        if not acc and r.get("none_example"):
            none_rows.append({"id": r["id"], "family": r["family"], "kind": "none", "user": r["user"] + "\n\n" + suffix,
                              "target": "PLAN: none", "p0_gold": r["p0_gold"]})
    rng = random.Random(a.seed)
    cap_none = int(a.none_max / (1 - a.none_max) * len(prog_rows)) if a.none_max < 1 else len(none_rows)
    rng.shuffle(none_rows)
    none_rows = sorted(none_rows[:cap_none], key=lambda x: x["id"])
    rows = prog_rows + none_rows
    rng.shuffle(rows)
    with open(a.out, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    S["sft"] = {"program_rows": len(prog_rows), "program_items": len({x["id"] for x in prog_rows}), "none_rows": len(none_rows),
                "none_available": sum(r.get("none_example", False) and not any(ok(s, a.a2_strict) for s in r.get("samples", []))
                                      for r in recs),
                "none_share": rate(len(none_rows), len(rows)), "cap200_excluded": len(cap), "a2_strict": a.a2_strict}
    S["stop_rule"] = {"accepted_programs": len(prog_rows), "min": a.min_programs,
                      "verdict": "STOP" if len(prog_rows) < a.min_programs else "OK"}
    json.dump(S, open(a.out + ".stats.json", "w"), indent=1, ensure_ascii=False)
    short = {k: v for k, v in S.items() if k != "by_family"}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    print("per family (items, item acceptance, sample acceptance, item acceptance under strict A2):")
    for f, b in S["by_family"].items():
        print(f"  {f:40s} {b['items']:6d} {b['item_rate']!s:>8} {b['sample_rate']!s:>8} {b['item_rate_a2_strict']!s:>8}")
    print("families < 10 %:", ", ".join(S["families_below_10pct"]) or "none")
    if S["stop_rule"]["verdict"] == "STOP":
        print(f"STOP: {len(prog_rows)} accepted programs < {a.min_programs} -> C1 stops, report", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
