"""PLAN_JEV §4-F: (i) prompt tokens/decision on dev3 EVEN + OD EVEN (pinned prompt, chat template via server); (ii) raw latency of the
1-token readout on L40S llama-server (-np 1, d3 adapter scale 1), 200 OD EVEN items (first 200 rows), sequential, cache_prompt False.
usage: f_latency.py <url> <out.json> od_even_eval.jsonl dev3_even_eval.jsonl"""
import json, sys, time, statistics, http.client, urllib.parse, importlib.util, os
spec = importlib.util.spec_from_file_location("d1prompt", os.environ["D1_PROMPT"]); P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
U = urllib.parse.urlparse(sys.argv[1]); C = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
def call(path, body):
    C.request("POST", path, json.dumps(body), {"content-type": "application/json"}); r = C.getresponse(); return json.loads(r.read())
class Tok:
    def encode(self, t, add_special_tokens=False): return call("/tokenize", {"content": t, "add_special": bool(add_special_tokens)})["tokens"]
tok = Tok(); res = {"tokens": {}, "latency": {}}
def build(r):
    qq = P.as_question(r["question"]); user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
    return call("/apply-template", {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"], qq
for f in sys.argv[3:]:
    rows = [json.loads(l) for l in open(f)]; n = []
    for r in rows: p, _ = build(r); n.append(len(tok.encode(p, True)))  # server template text has no <bos>; add_special adds exactly one (checked: head [2,105,...])
    res["tokens"][os.path.basename(f)] = {"n": len(n), "mean": statistics.mean(n), "p95": sorted(n)[int(0.95 * len(n))], "max": max(n)}
import random, collections
allr = [json.loads(l) for l in open(sys.argv[3])]; byt = collections.defaultdict(list)
for r in allr: byt[r["template_id"]].append(r)
rng = random.Random(0); rows = []  # stage-1 latency sample: 200 items stratified by template (proportional, fixed seed)
for t, v in sorted(byt.items()): rows += rng.sample(v, min(len(v), max(1, round(200 * len(v) / len(allr)))))
longest = sorted(allr, key=lambda r: len(json.dumps(r["state"], ensure_ascii=False)), reverse=True)[:10]
s2rows = rng.sample(rows, 20) + longest  # stage-2 timing sample: 20 stratified + 10 longest prompts
res["latency_sample"] = {"stage1_n": len(rows), "templates": len(byt), "stage2_n": len(s2rows)}
lat = []
for r in rows:
    p, qq = build(r); t = time.perf_counter()
    call("/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": 200, "cache_prompt": False, "lora": [{"id": 0, "scale": 1}]})
    lat.append(time.perf_counter() - t)
q = sorted(lat); p50 = statistics.median(lat); p95 = q[int(0.95 * len(q))]
res["latency"] = {"n": len(lat), "raw_p50": p50, "raw_p95": p95, "raw_max": q[-1], "adj_p50": 2 * p50 + 0.15, "adj_p95": 2 * p95 + 0.15,
                  "note": "L40S llama-server Q4_0 + d3 f16 LoRA, -np 1, sequential, tokenisation/template calls excluded from timing; board times on RTX PRO 6000"}
pre, tps = [], []  # stage-2 (base, LoRA scale 0) thinking speed, single stream: prefill of the thinking prompt and decode tok/s (128 tokens)
for r in s2rows:
    qq = P.as_question(r["question"]); user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
    pt = call("/apply-template", {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
    g = call("/completion", {"prompt": pt, "n_predict": 128, "temperature": 0, "cache_prompt": False, "lora": [{"id": 0, "scale": 0}]})
    pre.append(g["timings"]["prompt_ms"] / 1000); tps.append(g["timings"]["predicted_per_second"])
st2 = {}
for B in (64, 128, 192, 256, 384, 512):  # real stage-2 pass: thinking prompt prefill + exactly B decode tokens (no stop) + readout call
    ts = []
    for r in s2rows:
        qq = P.as_question(r["question"]); user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
        msgs = [{"role": "user", "content": user}]
        pt = call("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
        pe = call("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        t = time.perf_counter()
        g = call("/completion", {"prompt": pt, "n_predict": B, "temperature": 0, "ignore_eos": True, "cache_prompt": False, "lora": [{"id": 0, "scale": 0}]})
        call("/completion", {"prompt": pe[: -len("<channel|>")] + g["content"] + "<channel|>", "n_predict": 1, "temperature": 0, "n_probs": 200, "cache_prompt": False, "lora": [{"id": 0, "scale": 0}]})
        ts.append(time.perf_counter() - t)
    q = sorted(ts); st2[str(B)] = {"p50": statistics.median(ts), "p95": q[int(0.95 * len(q))], "max": q[-1]}
res["stage2_sec"] = st2
res["think"] = {"n": len(pre), "prefill_sec_p50": statistics.median(pre), "decode_tok_per_sec": statistics.median(tps), "note": "L40S, -np 1, base (scale 0)"}
allm = [v["mean"] for v in res["tokens"].values()]
res["gate"] = {"token_cap_12b": 2870, "token_mean_max": max(allm), "token_pass_20pct_margin": max(allm) <= 0.8 * 2870,
               "token_pass_31b_cap_1080_20pct": max(allm) <= 0.8 * 1080, "latency_pass": res["latency"]["adj_p50"] <= 1.233}
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1))
