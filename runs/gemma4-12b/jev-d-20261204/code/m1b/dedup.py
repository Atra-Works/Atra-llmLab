"""Stage 3: dedup within and across sources.
(a) exact SHA-256 of normalised text (NFKC, lowercase, punctuation->space, ws collapsed; numbers masked to <n> for EXTERNAL
    sources; generated sources keep numbers, else every template instance would collapse);
(b) MinHash (word 13-gram shingles, 128 perm) LSH Jaccard >= 0.8 across all sources.
Priority order (earlier wins): gsm8k, mathqa, aqua (=> MathQA/AQuA cross-dedup drops the AQuA copy), numina_tir, finqa, convfinqa, tatqa, generated.
Finance text = doc id + question (questions alone are generic). -> interm/dedup.jsonl"""
import collections, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasketch import MinHash, MinHashLSH
from common import norm, sha, words, read_jsonl, write_jsonl, HERE

ORDER = ["gsm8k", "mathqa", "aqua", "numina_tir", "finqa", "convfinqa", "tatqa", "dm_arith", "dm_units", "dm_time", "dm_prob", "dm_compare", "own_dates"]
FIN = {"finqa", "convfinqa", "tatqa"}


def text(r):
    return (f"{r['doc']} " if r["src"] in FIN else "") + r["q"]


def mh(t):
    w = words(t); m = MinHash(num_perm=128, seed=7)
    sh = [" ".join(w[i:i + 13]) for i in range(max(1, len(w) - 12))]
    for s in sh: m.update(s.encode())
    return m


if __name__ == "__main__":
    rows = read_jsonl(f"{HERE}/interm/raw.jsonl") + read_jsonl(f"{HERE}/interm/fresh.jsonl")
    rows.sort(key=lambda r: ORDER.index(r["src"]))
    cnt = collections.Counter(); seen = set(); keep = []
    for r in rows:
        h = sha(norm(text(r), mask_numbers=not (r["src"].startswith("dm_") or r["src"] == "own_dates")))
        if h in seen: cnt[r["src"] + ":drop_sha"] += 1; continue
        seen.add(h); keep.append(r)
    with Pool() as p: hv = p.map(mh, [text(r) for r in keep], chunksize=500)
    lsh = MinHashLSH(threshold=0.8, num_perm=128); out = []; cross = collections.Counter()
    for i, (r, v) in enumerate(zip(keep, hv)):
        m = v
        hits = lsh.query(m)
        if hits:
            other = keep[hits[0]]["src"]; cnt[r["src"] + ":drop_minhash"] += 1
            if other != r["src"]: cross[f"{r['src']}<-{other}"] += 1
            continue
        lsh.insert(i, m); out.append(r)
    for s in ORDER: cnt[s + ":in"] = sum(x["src"] == s for x in rows); cnt[s + ":out"] = sum(x["src"] == s for x in out)
    write_jsonl(f"{HERE}/interm/dedup.jsonl", out)
    res = {"counts": dict(sorted(cnt.items())), "cross_source_minhash": dict(cross)}
    json.dump(res, open(f"{HERE}/interm/dedup_counts.json", "w"), indent=1); print(json.dumps(res, indent=1))
