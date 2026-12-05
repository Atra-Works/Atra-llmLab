"""Split inputs/ into job chunks (chunks/<name>.jsonl) + chunks/queue.json in run order: decision (pool, dset) -> programs (pset) ->
ja translate. Chunk sizes ~1 box-hour at the measured INT4 rate (459 items/h at K=4)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); IN = os.path.join(HERE, "inputs"); OUT = os.path.join(HERE, "chunks")
PLAN = [("pool", "stage1_pool.jsonl", "run", 2, 800), ("dset", "stage1_dset.jsonl", "run", 2, 800),
        ("pset", "programs_pset.jsonl", "run", 4, 450), ("jatr", "ja_queue.jsonl", "translate", 0, 1000)]


def main():
    os.makedirs(OUT, exist_ok=True); q = []
    for tag, fn, kind, k, size in PLAN:
        rows = open(os.path.join(IN, fn), encoding="utf-8").readlines()
        for i in range(0, len(rows), size):
            name = f"{tag}_{i // size:03d}"
            open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8").writelines(rows[i:i + size])
            q.append({"name": name, "phase": {"pool": "decision", "dset": "decision", "pset": "programs", "jatr": "ja_translate"}[tag],
                      "kind": kind, "k": k, "n": len(rows[i:i + size])})
    json.dump(q, open(os.path.join(OUT, "queue.json"), "w"), indent=0)
    print(len(q), "chunks", {p: sum(1 for c in q if c["phase"] == p) for p in ("decision", "programs", "ja_translate")})


if __name__ == "__main__":
    main()
