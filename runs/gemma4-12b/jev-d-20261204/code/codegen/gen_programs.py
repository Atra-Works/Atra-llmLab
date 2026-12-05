"""C1 program generation + acceptance (PLAN_CODE rev 3, section 2 C1).

run      per pool item: no-facts readout (serving decision LoRA) -> K format-P samples from the BASE model (all LoRA scales 0)
         under grammar_p.gbnf, T 0.7, n_predict 140 -> parse (G1) -> evaluator + guards G2-G5 -> A2 (generator meta, pool.py) ->
         A3 re-readout with the facts appended (same decision LoRA) -> one JSON line per item. Resumable (skips ids in --out).
placebo  A4 audit: up to 500 accepted (item, program) pairs; the facts are appended to a DIFFERENT random item of the same family;
         leaky if p(gold) of that item rises by > margin in > 10 % of pairs (exit code 3, C1 stops).

A3 (per sample) = facts readout margin p(gold) - max other >= --margin (0.2) AND item-level "facts can work":
     no-facts readout wrong OR p0(gold) < --tau-max (0.95 = the largest admissible tau_p candidate).
Items where the no-facts readout is already right with p0(gold) >= tau_max cannot be accepted (A3) nor be "none" examples, so they
are not sampled (skipped="easy"; their p0 is still recorded) unless --sample-all.
none example (item-level flag) = routed range (stage-1 confidence max(p0) < tau_max AND >= 2 numeric tokens) AND no sample passes
     A1-A3 AND the no-facts readout is correct.

usage: python gen_programs.py run --url http://<ip>:8080 --out c1_shard0.jsonl --shard 0/4 --dec-lora-id 0 --dec-lora-scale 1
       python gen_programs.py placebo --url ... --gen 'c1_shard*.jsonl' --out placebo.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import functools
import glob
import hashlib
import http.client
import json
import math
import os
import random
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pevaluator as E  # noqa: E402
import pformat as F  # noqa: E402
import pool as PL  # noqa: E402

P = F.P


# --------------------------------------------------------------------------- server client
class Server:
    def __init__(self, url: str, dec_id: int, dec_scale: float, gen_id: int = -1, gen_scale: float = 0.0):
        self.U = urllib.parse.urlparse(url)
        self.tl = threading.local()
        ads = self.call("/lora-adapters", None, method="GET")
        self.adapter_ids = [a["id"] for a in ads]
        if dec_id >= 0 and dec_id not in self.adapter_ids:
            raise SystemExit(f"decision LoRA id {dec_id} not loaded on {url}: {ads}")
        # every adapter listed explicitly: llama-server keeps the global scale for ids a request omits
        self.lora_dec = [{"id": i, "scale": (dec_scale if i == dec_id else 0.0)} for i in self.adapter_ids]
        self.lora_gen = [{"id": i, "scale": (gen_scale if i == gen_id else 0.0)} for i in self.adapter_ids]
        self.tok = self._Tok(self)

    def call(self, path, body, method="POST"):
        for attempt in range(4):
            try:
                c = getattr(self.tl, "c", None)
                if c is None:
                    c = self.tl.c = http.client.HTTPConnection(self.U.hostname, self.U.port, timeout=600)
                if method == "GET":
                    c.request("GET", path)
                else:
                    c.request("POST", path, json.dumps(body), {"content-type": "application/json"})
                r = c.getresponse(); d = r.read()
                if r.status != 200:
                    raise RuntimeError(f"{path} http {r.status} {d[:200]!r}")
                return json.loads(d)
            except (http.client.HTTPException, OSError):
                self.tl.c = None
                if attempt == 3:
                    raise
                time.sleep(1 + attempt * 2)

    class _Tok:
        def __init__(self, srv):
            self.srv = srv
            self.encode_cached = functools.lru_cache(maxsize=None)(self._enc)

        def _enc(self, t, sp):
            return tuple(self.srv.call("/tokenize", {"content": t, "add_special": sp})["tokens"])

        def encode(self, text, add_special_tokens=False):
            return list(self.encode_cached(text, bool(add_special_tokens)))

    def template(self, user: str) -> str:
        return self.call("/apply-template", {"messages": [{"role": "user", "content": user}],
                                             "chat_template_kwargs": {"enable_thinking": False}})["prompt"]

    def readout(self, state, question) -> tuple[list[float], dict]:
        """student_probs.py's readout: option softmax over max-pooled single-token forms, decision LoRA."""
        qq = P.as_question(question)
        prompt = self.template(F.user_text(self.tok, state, question))
        groups = P.readout_ids(self.tok, qq); wanted = {i for g in groups for i in g}
        res = self.call("/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": 200, "post_sampling_probs": False,
                                        "cache_prompt": True, "lora": self.lora_dec})
        lp = {x["id"]: x["logprob"] for x in res["completion_probabilities"][0]["top_logprobs"]}; floor = min(lp.values())
        scores = [max(lp.get(i, floor) for i in g) for g in groups]; m = max(scores)
        ex = [math.exp(s - m) for s in scores]; probs = [x / sum(ex) for x in ex]
        return probs, {"prompt_n": res.get("timings", {}).get("prompt_n"), "label_mass": round(sum(math.exp(lp[i]) for i in wanted if i in lp), 5)}

    def sample(self, prompt: str, grammar: str, temp: float, n_predict: int, seed: int) -> dict:
        res = self.call("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": temp, "top_k": 0, "top_p": 1.0,
                                        "min_p": 0.0, "seed": seed, "grammar": grammar, "cache_prompt": True, "lora": self.lora_gen})
        tm = res.get("timings", {})
        return {"text": res["content"], "n_tok": tm.get("predicted_n", res.get("tokens_predicted")),
                "truncated": bool(res.get("stop_type") == "limit" or res.get("stopped_limit") or res.get("truncated")),
                "pred_ms": tm.get("predicted_ms"), "prompt_n": tm.get("prompt_n")}


def _margin(probs, g):
    others = [p for i, p in enumerate(probs) if i != g]
    return probs[g] - (max(others) if others else 0.0)


def _seed(item_id: str, k: int) -> int:
    return int(hashlib.sha1(f"{item_id}#{k}".encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------- one item
def process_item(srv: Server, r: dict, a, grammar: str, sample_pool: cf.Executor) -> dict:
    t0 = time.time()
    q = r["question"]; g = F.gold_index(q, r["expected"])
    probs0, info0 = srv.readout(r["state"], q)
    pred0 = max(range(len(probs0)), key=probs0.__getitem__)
    numtok = F.numeric_token_count(r["state"])
    conf0 = max(probs0)
    rec = {"id": r["id"], "family": PL.family(r), "src": r.get("_src"), "lang": r.get("lang"), "gold": g,
           "probs0": [round(p, 6) for p in probs0], "pred0": pred0, "correct0": pred0 == g, "p0_gold": round(probs0[g], 6),
           "conf0": round(conf0, 6), "numtok": numtok, "routed": conf0 < a.tau_max and numtok >= 2,
           "a3_pre": (pred0 != g) or probs0[g] < a.tau_max, "prompt_n": info0["prompt_n"]}
    meta = PL.meta_for(r)
    rec["meta_status"] = meta.status
    if not rec["a3_pre"] and not a.sample_all:
        rec.update(skipped="easy", samples=[], n_accepted=0, none_example=False, sec=round(time.time() - t0, 3))
        return rec
    user = F.user_text(srv.tok, r["state"], q)
    prompt = srv.template(user + "\n\n" + F.SUFFIX)
    futs = [sample_pool.submit(srv.sample, prompt, grammar, a.temp, a.n_predict, _seed(r["id"], k)) for k in range(a.k)]
    text = F.item_text(r)
    pool_lits = E.literal_pool(text)
    codes = [c for c, _ in P.aliases(srv.tok, list(q["criteria"].keys()))] if P.as_question(q).type == "choice" else []
    samples = []
    for k, fu in enumerate(futs):
        try:
            s = fu.result()
        except Exception as e:  # noqa
            samples.append({"k": k, "error": f"{type(e).__name__}: {str(e)[:160]}", "a1": False, "accepted": False}); continue
        p = F.parse_program(s["text"])
        s.update(k=k, g1=p["ok"] and not s["truncated"], none=p["none"], parse_err=p["err"], plan=p["plan"], code=p["code"],
                 fact_names=p["facts"])
        s.update(g2=False, g3=False, g4=False, g5=False, a1=False, a2=None, a3=False, accepted=False)
        if s["g1"] and not p["none"]:
            c = E.check_program(p["code"], p["facts"], text, q, codes, timeout=a.exec_timeout, pool=pool_lits)
            s.update(g2=c["g2"], g3=c["g3"], g4=c["g4"], g5=c["g5"], exec_err=c["err"], ungrounded=c["ungrounded"],
                     guard_reasons=c["reasons"], exec_ms=c.get("exec_ms"))
            s["facts"] = [[n, E.render_value(v), E.json_value(v)] for n, v in c["facts"]]
            s["a1"] = c["pass"]
            if s["a1"] and meta.status == "ok":
                m = meta.a2(c["facts"]); s.update(a2=m["a2"], a2_strict=m["a2_strict"], a2_status=m["status"])
        samples.append(s)
    # A3: one re-readout per distinct fact set among samples passing A1 (and A2 when meta exists, unless --a2 report)
    need = {}
    for s in samples:
        if s.get("a1") and (s["a2"] is not False or a.a2 == "report"):
            key = tuple((n, v) for n, v, _ in s["facts"])
            need.setdefault(key, []).append(s)
    for key, ss in need.items():
        probs, _ = srv.readout(F.append_facts(r["state"], list(key)), q)
        mg = _margin(probs, g)
        for s in ss:
            s["probs_f"] = [round(p, 6) for p in probs]; s["margin_f"] = round(mg, 6)
            s["a3"] = rec["a3_pre"] and mg >= a.margin
            a2_ok = s["a2"] is not False or a.a2 == "report"
            s["accepted"] = bool(s["a1"] and a2_ok and s["a3"])
    rec["samples"] = samples
    rec["n_accepted"] = sum(s.get("accepted", False) for s in samples)
    rec["none_example"] = bool(rec["routed"] and rec["correct0"] and rec["n_accepted"] == 0)
    if rec["n_accepted"] or rec["none_example"]:
        rec["user"] = user  # the exact user turn (without SUFFIX) for build_sft
    rec["n_readouts"] = 1 + len(need)
    rec["gen_tokens"] = sum((s.get("n_tok") or 0) for s in samples)
    rec["sec"] = round(time.time() - t0, 3)
    return rec


def cmd_run(a):
    grammar = open(a.grammar, encoding="utf-8").read()
    pool = PL.load_pool(a.pool_files)
    if not a.include_cap:
        cap = PL.cap200_ids(pool)
        pool = [r for r in pool if r["id"] not in cap]
    if not PL._gens()[1] and not a.allow_no_meta:
        raise SystemExit("generators not importable: A2 would silently not apply (ship gen/ gen_p3/ gen_b/ or pass --allow-no-meta)")
    si, sn = map(int, a.shard.split("/"))
    items = [r for i, r in enumerate(pool) if i % sn == si]
    if a.ids_file:
        keep = set(json.load(open(a.ids_file))) if a.ids_file.endswith(".json") else {l.strip() for l in open(a.ids_file)}
        items = [r for r in items if r["id"] in keep]
    if a.limit:
        items = items[: a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try: done.add(json.loads(line)["id"])
            except json.JSONDecodeError: pass
    todo = [r for r in items if r["id"] not in done]
    print(f"[run] shard {a.shard}: {len(items)} items, {len(done)} done, {len(todo)} to do", flush=True)
    srvs = [Server(u, a.dec_lora_id, a.dec_lora_scale, a.gen_lora_id, a.gen_lora_scale) for u in a.url]
    out = open(a.out, "a"); lock = threading.Lock()
    prog_path = a.out + ".progress.json"
    st = {"items": 0, "gen_tokens": 0, "readouts": 0, "accepted_items": 0, "accepted_samples": 0, "skipped_easy": 0, "errors": 0}
    t0 = time.time()
    sample_pool = cf.ThreadPoolExecutor(max_workers=a.slots * len(srvs))

    def work(ix_r):
        ix, r = ix_r
        srv = srvs[ix % len(srvs)]
        try:
            rec = process_item(srv, r, a, grammar, sample_pool)
        except Exception as e:  # noqa
            rec = {"id": r["id"], "family": PL.family(r), "error": f"{type(e).__name__}: {str(e)[:200]}"}
        with lock:
            if "error" in rec:
                st["errors"] += 1
                if a.retry_errors:  # leave it out of the file so a rerun retries it
                    print(f"[err] {rec['id']}: {rec['error']}", flush=True); return
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            st["items"] += 1; st["gen_tokens"] += rec.get("gen_tokens", 0); st["readouts"] += rec.get("n_readouts", 1)
            st["accepted_items"] += rec.get("n_accepted", 0) > 0; st["accepted_samples"] += rec.get("n_accepted", 0)
            st["skipped_easy"] += rec.get("skipped") == "easy"
            if st["items"] % a.log_every == 0 or st["items"] == len(todo):
                el = time.time() - t0
                prog = dict(st, elapsed_s=round(el, 1), items_total=len(todo), done_before=len(done),
                            items_per_hour=round(st["items"] / el * 3600, 1) if el else None,
                            gen_tok_per_s=round(st["gen_tokens"] / el, 1) if el else None)
                json.dump(prog, open(prog_path, "w"))
                print(f"[run] {json.dumps(prog)}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, enumerate(todo)))
    sample_pool.shutdown()
    print("DONE", json.dumps(st), flush=True)


# --------------------------------------------------------------------------- A4 placebo
def cmd_placebo(a):
    recs = []
    for path in sorted(set(sum((glob.glob(gp) for gp in a.gen), []))):
        for line in open(path):
            r = json.loads(line)
            if r.get("n_accepted"):
                best = max((s for s in r["samples"] if s.get("accepted")), key=lambda s: s["margin_f"])
                recs.append((r["id"], r["family"], [(n, v) for n, v, _ in best["facts"]]))
    pool = PL.load_pool(a.pool_files)
    by_fam = {}
    for r in pool:
        by_fam.setdefault(PL.family(r), []).append(r)
    rng = random.Random(a.seed)
    recs.sort()
    audit = rng.sample(recs, min(a.n, len(recs)))
    srv = Server(a.url[0], a.dec_lora_id, a.dec_lora_scale)
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            x = json.loads(line); done[x["donor"]] = x
    out = open(a.out, "a"); lock = threading.Lock()

    def one(t):
        donor, fam, facts = t
        if donor in done:
            return done[donor]
        cands = [r for r in by_fam.get(fam, []) if r["id"] != donor]
        if not cands:
            return None
        tgt = random.Random(f"{a.seed}:{donor}").choice(cands)
        g = F.gold_index(tgt["question"], tgt["expected"])
        p0, _ = srv.readout(tgt["state"], tgt["question"])
        p1, _ = srv.readout(F.append_facts(tgt["state"], facts), tgt["question"])
        x = {"donor": donor, "target": tgt["id"], "family": fam, "p0_gold": round(p0[g], 6), "p1_gold": round(p1[g], 6),
             "raised": p1[g] - p0[g] > a.margin}
        with lock:
            out.write(json.dumps(x) + "\n"); out.flush()
        return x

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = [x for x in ex.map(one, audit) if x]
    frac = sum(x["raised"] for x in res) / max(1, len(res))
    verdict = "LEAKY" if frac > a.max_raised else "OK"
    summ = {"n": len(res), "raised": sum(x["raised"] for x in res), "frac": round(frac, 4), "threshold": a.max_raised, "verdict": verdict}
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)
    sys.exit(3 if verdict == "LEAKY" else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "placebo"):
        s = sub.add_parser(name)
        s.add_argument("--url", action="append", required=True, help="llama-server URL (repeat for several servers)")
        s.add_argument("--out", required=True)
        s.add_argument("--pool-files", nargs="*", default=None)
        s.add_argument("--dec-lora-id", type=int, required=True, help="serving decision LoRA adapter id on the server (required)")
        s.add_argument("--dec-lora-scale", type=float, required=True)
        s.add_argument("--margin", type=float, default=0.2)
        s.add_argument("--workers", type=int, default=8)
    r = sub.choices["run"]
    r.add_argument("--shard", default="0/1")
    r.add_argument("--k", type=int, default=8)
    r.add_argument("--temp", type=float, default=0.7)
    r.add_argument("--n-predict", type=int, default=140)
    r.add_argument("--tau-max", type=float, default=0.95, help="largest admissible tau_p candidate")
    r.add_argument("--gen-lora-id", type=int, default=-1, help="-1 = base model (all adapters at scale 0)")
    r.add_argument("--gen-lora-scale", type=float, default=0.0)
    r.add_argument("--a2", choices=["strict", "report"], default="strict", help="strict: A2 required for meta items")
    r.add_argument("--sample-all", action="store_true", help="also sample items the readout already gets right with p0 >= tau_max")
    r.add_argument("--include-cap", action="store_true", help="do not exclude the CAP-200 slice")
    r.add_argument("--exec-timeout", type=float, default=0.05)
    r.add_argument("--slots", type=int, default=32, help="concurrent sample requests per server")
    r.add_argument("--grammar", default=F.GRAMMAR_PATH)
    r.add_argument("--ids-file", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--log-every", type=int, default=25)
    r.add_argument("--allow-no-meta", action="store_true", help="run even if the generators cannot be imported (no A2)")
    r.add_argument("--retry-errors", action="store_true", help="do not write errored items (a rerun retries them)")
    pz = sub.choices["placebo"]
    pz.add_argument("--gen", nargs="+", required=True, help="gen_programs output files / globs")
    pz.add_argument("--n", type=int, default=500)
    pz.add_argument("--seed", type=int, default=0)
    pz.add_argument("--max-raised", type=float, default=0.10)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_placebo(a)


if __name__ == "__main__":
    main()
