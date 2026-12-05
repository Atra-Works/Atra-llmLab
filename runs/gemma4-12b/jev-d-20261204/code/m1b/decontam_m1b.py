"""Stage 4 / gate G-T5: hash-only decontamination. BLINDED: reads protected files inside this script only and writes/prints
COUNTS and dropped NEW-item ids only; no protected text is printed or stored (only hash sets in memory).
Protected: GSM8K test, MATH test (all subjects) + MATH-500, MGSM (all languages), AQuA test+validation, MathQA test+validation,
FinQA dev+test, ConvFinQA dev+test, TAT-QA dev+test(+gold), public JevBench (easy/original/hard; loader as gen_p3/decontam_p3.py),
our eval sets (explicit list) + every eval file decontam_p3.py scans (OD, dev2, dev3, other *_eval/*odd*/phase3 files).
Rules (on normalised text; new text = question (+ state)):
  1 full SHA-256 of normalised question equal (numbers kept, and numbers masked) -> drop
  2 shares >= 3 word-13-gram shingle hashes with any protected item (>= 1 if the new question has < 30 words) -> drop
  3 MinHash Jaccard >= 0.8 (13-gram, 128 perm) vs any protected item -> drop
  4 finance: document id (filename / table uid) appears in protected FinQA/ConvFinQA/TAT-QA dev/test -> drop (doc grouping)
Pass 2 (verification, G-T5): rerun rules on the kept set -> must be 0 hits."""
import glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasketch import MinHash, MinHashLSH
from common import norm, sha, shingles, words, read_jsonl, write_jsonl, HERE

TR = os.path.join(HERE, ".."); RUNS = os.path.join(TR, "runs"); P = os.path.join(HERE, "raw", "protected")
JEV_CANDS = [os.environ.get("JEVB", os.path.join(P, "jevbench")), "/private/tmp/jevb", "/private/tmp/jevb-aws-handoff", "/private/tmp/jev-eval-aws/jevb"]
OUR = ["runs/jev/d-20261204/od_even_eval.jsonl", "runs/jev/d-20261204/dev3_even_eval.jsonl", "runs/jev/dev3_odd.jsonl", "runs/phase3/od_odd.jsonl",
       "runs/phase3/dev2_even.jsonl", "runs/phase3/dev2_odd.jsonl", "runs/jev/p3/p3_heldout_clean.jsonl"]
SKIP_PREFIX = ("think_", "d2_", "d3_")


def load(path):
    out = []
    try:
        for l in open(path):
            try: r = json.loads(l)
            except ValueError: continue
            if isinstance(r, dict): out.append(r)
    except Exception as e:
        print(f"[warn] cannot read {os.path.basename(path)}: {type(e).__name__}")
    return out


def item_txt(it):  # as train/overlap2.item_txt
    q = it.get("question") or {}
    if not isinstance(q, dict): return str(it.get("state") or "") + "\n" + str(q)
    c = q.get("criteria") or {}
    s = it.get("state"); s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    return s + "\n" + str(q.get("instructions", "")) + "\n" + " ".join(str(o) for o in (c.values() if isinstance(c, dict) else c))


def protected():
    T = {}; docs = set(); nfiles = {}
    def pq(name, pattern, col):
        fs = glob.glob(os.path.join(P, pattern), recursive=True); nfiles[name] = len(fs)
        T[name] = [str(x) for f in fs for x in pd.read_parquet(f)[col]]
    pq("gsm8k_test", "openai_gsm8k/**/test-*.parquet", "question")
    pq("math_test", "EleutherAI_hendrycks_math/**/test-*.parquet", "problem")
    pq("mgsm", "juletxara_mgsm/**/test-*.parquet", "question")
    pq("aqua_test_val", "deepmind_aqua_rat/**/*.parquet", "question")
    pq("mathqa_test_val", "allenai_math_qa/**/*.parquet", "Problem")
    T["math500"] = [r.get("problem", "") for r in load(os.path.join(P, "HuggingFaceH4_MATH-500", "test.jsonl"))]
    T["finqa_dev_test"] = []
    for f in glob.glob(os.path.join(P, "finqa", "*.json")):
        for x in json.load(open(f)):
            docs.add(x.get("filename")); T["finqa_dev_test"].append(x["qa"]["question"])
    T["convfinqa_dev_test"] = []
    for f in glob.glob(os.path.join(P, "convfinqa", "*.json")):
        for x in json.load(open(f)):
            docs.add(x.get("filename"))
            for k in ("qa", "qa_0", "qa_1"):
                if k in x: T["convfinqa_dev_test"].append(x[k]["question"])
            if "questions" in x: T["convfinqa_dev_test"] += [str(q) for q in x["questions"]]
    T["tatqa_dev_test"] = []
    for f in glob.glob(os.path.join(P, "next-tat_TAT-QA", "*.json")):
        for d in json.load(open(f)):
            docs.add(d["table"]["uid"]); T["tatqa_dev_test"] += [q["question"] for q in d["questions"]]
    jdir = next((os.path.join(c, "datasets", "public") for c in JEV_CANDS if os.path.isdir(os.path.join(c, "datasets", "public"))), None)
    T["jevbench_public"] = [item_txt(r) for t in ("easy", "original", "hard") for r in (load(os.path.join(jdir, t + ".jsonl")) if jdir else [])]
    our = [os.path.join(TR, f) for f in OUR]
    od = [os.path.join(RUNS, "calib", "od_items.jsonl"), os.path.join(RUNS, "phase3", "od_even.jsonl")] + sorted(glob.glob(os.path.join(RUNS, "phase1b", "od_*.jsonl")))
    d3 = sorted(glob.glob(os.path.join(RUNS, "jev", "dev3_*.jsonl")))
    other = sorted(set(glob.glob(os.path.join(RUNS, "jev", "*_eval.jsonl")) + glob.glob(os.path.join(RUNS, "phase3", "*.jsonl"))
                       + glob.glob(os.path.join(RUNS, "**", "*odd*.jsonl"), recursive=True)))
    other = [f for f in other if not os.path.basename(f).startswith(SKIP_PREFIX)]
    evf = sorted(set(our + od + d3 + other)); nfiles["our_eval_files"] = len(evf)
    nfiles["our_eval_explicit_found"] = sum(os.path.exists(f) for f in our)
    T["our_eval"] = [item_txt(r) for f in evf for r in load(f) if r.get("state") is not None or r.get("question") is not None]
    return T, docs, nfiles, bool(jdir)


def mh(t):
    w = words(t); m = MinHash(num_perm=128, seed=7)
    for i in range(max(1, len(w) - 12)): m.update(" ".join(w[i:i + 13]).encode())
    return m


def main():
    T, docs, nfiles, jfound = protected()
    H = set(); SH = {}; lsh = MinHashLSH(threshold=0.8, num_perm=128); k = 0
    for name, texts in T.items():
        for t in texts:
            H.add(sha(norm(t))); H.add(sha(norm(t, True)))
            for s in shingles(t): SH[s] = SH.get(s, 0) + 1
            lsh.insert(f"p{k}", mh(t)); k += 1
    # protected items often embed the question at the end of a long state: also hash every protected text's last line
    for texts in T.values():
        for t in texts:
            last = str(t).strip().split("\n")[-1]
            H.add(sha(norm(last)))
    items = read_jsonl(f"{HERE}/interm/dedup.jsonl")

    def hits(r):
        q = r["q"]; h = []
        if sha(norm(q)) in H or sha(norm(q, True)) in H: h.append("hash")
        sh = shingles(q + ("\n" + r["state"] if r.get("state") else ""))
        n = sum(1 for s in sh if s in SH)
        if n >= (1 if len(words(q)) < 30 else 3): h.append("shingle")
        if lsh.query(mh(q)): h.append("minhash")
        if r.get("doc") and r["doc"] in docs: h.append("doc")
        return h

    kept, dropped, by = [], [], {}
    for r in items:
        h = hits(r)
        if h:
            dropped.append(r["sid"])
            for x in h: by[f"{r['src']}:{x}"] = by.get(f"{r['src']}:{x}", 0) + 1
        else: kept.append(r)
    verify = sum(1 for r in kept if hits(r))
    write_jsonl(f"{HERE}/interm/clean.jsonl", kept)
    summ = {"jevbench_found": jfound, "protected_counts": {k: len(v) for k, v in T.items()}, "protected_docs": len(docs), "files": nfiles,
            "n_in": len(items), "n_dropped": len(dropped), "n_kept": len(kept), "drops_by_source_rule": dict(sorted(by.items())),
            "per_source_kept": {s: sum(r["src"] == s for r in kept) for s in sorted({r["src"] for r in items})},
            "G_T5_verify_hits_after_drop": verify}
    json.dump({**summ, "dropped_ids": dropped}, open(f"{HERE}/interm/decontam_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
