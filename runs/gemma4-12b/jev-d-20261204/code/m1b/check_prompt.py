"""Step 7: train/prompt.py builds prompts for 20 items per source (P and D) with the Gemma-4-12B tokenizer; readout ids resolve."""
import collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import prompt as Pm
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(glob.glob("/Users/hayato/models/managed/huggingface/hub/models--mlx-community--gemma-4-12B-it-bf16/snapshots/*")[0])
res = {}
for name in ("pset", "dset"):
    by = collections.defaultdict(list)
    for l in open(os.path.join(HERE, name + ".jsonl")):
        it = json.loads(l)
        if len(by[it["meta"]["source"]]) < 20: by[it["meta"]["source"]].append(it)
    for s, its in sorted(by.items()):
        lens = []
        for it in its:
            q = Pm.as_question(it["question"]); txt = Pm.render(tok, it["state"], q); ids = Pm.readout_ids(tok, q)
            assert len(ids) == (len(q.criteria) if q.type != "noul" else 2) and all(ids)
            if q.type == "choice": assert list(q.criteria).index(it["expected"]) == it["gold_index"]
            lens.append(len(tok.encode(txt)))
        res[f"{name}:{s}"] = {"ok": len(its), "max_tokens": max(lens), "mean_tokens": round(sum(lens) / len(lens))}
json.dump(res, open(os.path.join(HERE, "interm", "prompt_check.json"), "w"), indent=1)
print(json.dumps(res))
