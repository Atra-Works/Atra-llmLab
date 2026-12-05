"""1-token decision latency breakdown (prefill -> decision), llama-server -np 1, sequential, cache_prompt False, LoRA scale 1.
Same 200-item stratified OD EVEN sample as f_latency.py. usage: lat_breakdown.py <url> od_even_eval.jsonl out.json"""
import json, sys, time, statistics, http.client, urllib.parse, importlib.util, os, random, collections
spec = importlib.util.spec_from_file_location("d1prompt", os.environ["D1_PROMPT"]); P = importlib.util.module_from_spec(spec); sys.modules["d1prompt"] = P; spec.loader.exec_module(P)
U = urllib.parse.urlparse(sys.argv[1]); C = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
def call(path, body):
    C.request("POST", path, json.dumps(body), {"content-type": "application/json"}); r = C.getresponse(); return json.loads(r.read())
class Tok:
    def encode(self, t, add_special_tokens=False): return call("/tokenize", {"content": t, "add_special": bool(add_special_tokens)})["tokens"]
tok = Tok()
allr = [json.loads(l) for l in open(sys.argv[2])]; byt = collections.defaultdict(list)
for r in allr: byt[r["template_id"]].append(r)
rng = random.Random(0); rows = []
for t, v in sorted(byt.items()): rows += rng.sample(v, min(len(v), max(1, round(200 * len(v) / len(allr)))))
out = []
for k, r in enumerate(rows):
    t0 = time.perf_counter()
    qq = P.as_question(r["question"]); user = f"{P.state_block(r['state'], P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"
    p = call("/apply-template", {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    t1 = time.perf_counter()
    g = call("/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": 200, "cache_prompt": False, "lora": [{"id": 0, "scale": 1}]})
    t2 = time.perf_counter(); tm = g["timings"]
    if k >= 3: out.append({"prep_s": t1 - t0, "call_s": t2 - t1, "prompt_n": tm["prompt_n"], "prefill_ms": tm["prompt_ms"], "decode_ms": tm["predicted_ms"]})
def st(v): q = sorted(v); return {"p50": round(statistics.median(v), 4), "p95": round(q[int(0.95 * len(q))], 4), "max": round(q[-1], 4), "mean": round(statistics.mean(v), 4)}
res = {"n": len(out), "note": "first 3 requests discarded as warm-up", "prompt_tokens": st([x["prompt_n"] for x in out]),
       "prefill_ms": st([x["prefill_ms"] for x in out]), "decode_1tok_ms": st([x["decode_ms"] for x in out]),
       "server_total_ms": st([x["prefill_ms"] + x["decode_ms"] for x in out]), "http_call_s": st([x["call_s"] for x in out]),
       "client_prep_s(template+tokenize calls)": st([x["prep_s"] for x in out]),
       "prefill_us_per_token": st([1000 * x["prefill_ms"] / x["prompt_n"] for x in out]),
       "overhead_ms(call - server)": st([1000 * x["call_s"] - x["prefill_ms"] - x["decode_ms"] for x in out])}
json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res, indent=1))
