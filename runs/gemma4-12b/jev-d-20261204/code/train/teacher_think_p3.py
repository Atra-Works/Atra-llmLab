"""PLAN_JEV v4 §3 / stage C: teacher targets from the BASE model (LoRA scale 0 or no LoRA) on one llama-server.
Per item: t0 = no-think 1-token readout (softmax over option groups, T=1, as distill2's t0); then native thinking
(enable_thinking template, budget 1536, temperature 0, stop "<channel|>") and the readout at
p_eval[:-len("<channel|>")] + thought + "<channel|>" -- exactly cascade.py stage 2. t_think renormalised over options;
mass = full-vocab probability on the option groups (sum of per-group max prob) before renormalisation.
Writes the input item fields + gold, type, n_opt, t0, t0_mass, t_think, mass, truncated, think_tokens, sec. Resumable.
usage: teacher_think.py URL items.jsonl out.jsonl [--budget 1536] [--no-lora] [--limit N]"""
import argparse, functools, http.client, importlib.util, json, math, os, sys, time, urllib.parse
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("d1prompt", os.environ.get("D1_PROMPT", os.path.join(HERE, "prompt.py")))
P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("items"); ap.add_argument("out")
ap.add_argument("--budget", type=int, default=1536); ap.add_argument("--no-lora", action="store_true"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); U = urllib.parse.urlparse(a.url); conn = {}


def call(path, body):
    for att in (0, 1):
        try:
            c = conn.get("c") or conn.setdefault("c", http.client.HTTPConnection(U.hostname, U.port, timeout=1800))
            c.request("POST", path, json.dumps(body), {"content-type": "application/json"}); r = c.getresponse(); d = r.read()
            if r.status != 200: raise RuntimeError(f"{path} {r.status} {d[:160]}")
            return json.loads(d)
        except (http.client.HTTPException, OSError):
            conn.pop("c", None)
            if att: raise


@functools.lru_cache(maxsize=None)
def enc(t, sp): return tuple(call("/tokenize", {"content": t, "add_special": sp})["tokens"])


class Tok:
    def encode(self, text, add_special_tokens=False): return list(enc(text, bool(add_special_tokens)))


tok = Tok(); LORA = {} if a.no_lora else {"lora": [{"id": 0, "scale": 0.0}]}  # base model = scale 0


def readout(prompt, groups):
    """returns (probs renormalised over options, full-vocab mass on options)"""
    res = call("/completion", {"prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": 200, "cache_prompt": True, **LORA})
    lp = {x["id"]: x["logprob"] for x in res["completion_probabilities"][0]["top_logprobs"]}; fl = min(lp.values())
    sc = [max(lp.get(i, fl) for i in g) for g in groups]
    mass = sum(math.exp(max((lp[i] for i in g if i in lp), default=-1e9)) for g in groups)
    m = max(sc); e = [math.exp(v - m) for v in sc]; z = sum(e)
    return [round(x / z, 6) for x in e], round(min(mass, 1.0), 6)


def gold_of(qq, e):
    return (0 if e == "yes" else 1) if qq.type == "noul" else (int(e) if qq.type == "score" else list(qq.criteria).index(e))


def run_one(r):
    qq = P.as_question(r["question"]); g = gold_of(qq, str(r["expected"]))
    user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
    rec = {**r, "gold": g, "type": qq.type, "template": r.get("template_id") or r.get("source")}; t0 = time.time()
    try:
        msgs = [{"role": "user", "content": user}]; groups = P.readout_ids(tok, qq); rec["n_opt"] = len(groups)
        p_eval = call("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        rec["t0"], rec["t0_mass"] = readout(p_eval, groups)
        p_think = call("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
        gen = call("/completion", {"prompt": p_think, "n_predict": a.budget, "temperature": 0, "stop": ["<channel|>"], "cache_prompt": True, **LORA})
        txt = gen["content"]
        for pre in ("<|channel>thought\n", "<|channel>thought", "thought\n"):
            if txt.startswith(pre): txt = txt[len(pre):]; break
        assert p_eval.endswith("<channel|>")
        rec["t_think"], rec["mass"] = readout(p_eval[: -len("<channel|>")] + txt + "<channel|>", groups); rec["think_text"] = txt  # P3: thought text saved (PLAN_UP §8.2 R1/R3)
        rec.update(truncated=gen.get("stop_type") == "limit", think_tokens=gen.get("tokens_predicted"))
    except Exception as ex: rec["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    rec["sec"] = round(time.time() - t0, 2); return rec


items = [json.loads(l) for l in open(a.items)][: a.limit or None]
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set(); out = open(a.out, "a")
for r in items:
    if r["id"] in done: continue
    rec = run_one(r)
    if "error" in rec: time.sleep(30); rec = run_one(r); rec["retried"] = True
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
R = [json.loads(l) for l in open(a.out)]
ok = [x for x in R if "t_think" in x]
if R: print(json.dumps({"n": len(R), "errors": len(R) - len(ok), "think_acc": round(sum(max(range(len(x["t_think"])), key=x["t_think"].__getitem__) == x["gold"] for x in ok) / max(1, len(ok)), 4),
                        "trunc": round(sum(x["truncated"] for x in ok) / max(1, len(ok)), 4), "mean_think_tok": round(sum(x["think_tokens"] or 0 for x in ok) / max(1, len(ok)), 1),
                        "mean_sec": round(sum(x["sec"] for x in R) / len(R), 2)}))
