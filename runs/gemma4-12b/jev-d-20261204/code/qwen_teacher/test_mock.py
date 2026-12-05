"""Local test of teacher.py against a mocked vLLM (no GPU): JSON handling, scoring readout, grammar fallback, resume, pilot report.
usage: python test_mock.py --tok <qwen tokenizer dir>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
CALLS = {"think": 0, "score": 0, "prog": 0, "bad_prog": 0}


def make_handler(tok):
    A, B = (tok.encode(x, add_special_tokens=False)[0] for x in (" A", " B"))
    D0, D1 = (tok.encode(x, add_special_tokens=False)[0] for x in ("0", "1"))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            self._send({"version": "0.11.0"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            pr = body["prompt"]
            if body["max_tokens"] == 1:
                CALLS["score"] += 1
                assert pr.endswith("Answer:") or pr.endswith("Answer: "), pr[-40:]
                assert "choice" in body["structured_outputs"]
                assert body["logprobs"] == 20 and body["return_tokens_as_token_ids"]
                top = {f"token_id:{A}": -0.02, f"token_id:{B}": -4.0,
                       f"token_id:{D0}": -4.5, f"token_id:{D1}": -0.03, "token_id:13": -6.0}
                return self._send({"choices": [{"text": "A", "finish_reason": "length", "logprobs": {"top_logprobs": [top]}}],
                                   "usage": {"completion_tokens": 1}})
            if "json" in body.get("structured_outputs", {}):
                CALLS["translate"] = CALLS.get("translate", 0) + 1
                pay = json.loads(pr.split("Reply with the JSON object only.\n\n", 1)[1].split("<|im_end|>")[0])
                tr = {"state": "【訳】" + pay["state"], "instructions": "【訳】" + pay["instructions"],
                      "options": {k: "【訳】" + v for k, v in pay["options"].items()}}
                if CALLS["translate"] % 4 == 0:  # a dropped number must be caught
                    tr["state"] = re.sub(r"\d", "", tr["state"], count=1) if re.search(r"\d", tr["state"]) else tr["state"] + " 99"
                return self._send({"choices": [{"text": json.dumps(tr, ensure_ascii=False), "finish_reason": "stop"}],
                                   "usage": {"completion_tokens": 50}})
            if "structured_outputs" in body:
                CALLS["prog"] += 1
                assert "grammar" in body["structured_outputs"] and "</think>" in pr
                nums = re.findall(r"\d+", pr.split("<|im_start|>user")[-1])[:2] or ["1", "1"]
                if body["seed"] % 3 == 0 and "without changing your answer" in pr:  # grammar not applied -> fallback must fire
                    CALLS["bad_prog"] += 1
                    text = "Sure, here is the program: x = 1"
                else:
                    a, b = (nums + nums)[:2]
                    text = f"PLAN: add two numbers from the text\nv = {a} + {b}\nFACTS: v" if body["seed"] % 2 else "PLAN: none"
                return self._send({"choices": [{"text": text, "finish_reason": "stop"}], "usage": {"completion_tokens": 20}})
            CALLS["think"] += 1
            assert body["stop"] == ["</think>"] and abs(body["temperature"] - 0.6) < 1e-9 and pr.endswith("<think>\n")
            return self._send({"choices": [{"text": "Let me check the numbers.\nOption A fits.\n", "finish_reason": "stop"}],
                               "usage": {"completion_tokens": 123}})
    return H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tok", required=True); a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    srv = ThreadingHTTPServer(("<ip>", 0), make_handler(tok)); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = tempfile.mkdtemp()
    items = os.path.join(d, "items.jsonl")
    subprocess.run([sys.executable, os.path.join(HERE, "smoke_items.py"), "--out", items, "--n", "20"], check=True)
    out = os.path.join(d, "out.jsonl")
    cmd = [sys.executable, os.path.join(HERE, "teacher.py"), "run", "--url", f"http://<ip>:{port}", "--tok", a.tok,
           "--data", items, "--out", out, "--k", "3", "--workers", "4", "--no-a2"]
    subprocess.run(cmd + ["--limit", "8"], check=True)
    n8 = sum(1 for _ in open(out))
    assert n8 == 8, n8
    with open(out, "a") as f:  # torn line (killed mid-write) must not break resume
        f.write('{"id": "torn')
    lines = open(out).read().rsplit("\n", 1)[0] + "\n"; open(out, "w").write(lines)
    subprocess.run(cmd, check=True)  # resume: only the remaining 12
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 20 and len({r["id"] for r in recs}) == 20
    for r in recs:
        assert abs(sum(r["probs_mean"]) - 1) < 1e-3 and len(r["samples"]) == 3
        for s in r["samples"]:
            assert 0 < s["mass"] <= 1 and s["think_tokens"] == 123 and s["think"]
            if r["program_item"]:
                p = s["program"]
                assert p["grammar_ok"], p
                if p["mode"] == "fallback_nothink":
                    assert p["first_text"].startswith("Sure")
    ch = next(r for r in recs if r["type"] == "choice")
    # choice: A has 'A' (-0.4) and ' B' (-1.3) belongs to B -> p(A) = e^-0.4/(e^-0.4+e^-1.3) on 2-option-relevant ids
    import math
    pa = math.exp(-0.02) / (math.exp(-0.02) + math.exp(-4.0))
    assert abs(ch["probs_mean"][0] - pa) < 1e-5 and abs(ch["mass_mean"] - (math.exp(-0.02) + math.exp(-4.0))) < 1e-5, ch["probs_mean"]
    print("choice probs", ch["probs_mean"], "mass", ch["mass_mean"])
    sm = subprocess.run([sys.executable, os.path.join(HERE, "smoke_check.py"), out], capture_output=True, text=True)
    print(sm.stdout[-800:]); assert sm.returncode == 0, sm.stderr
    rep = os.path.join(d, "PILOT_REPORT.md")
    subprocess.run([sys.executable, os.path.join(HERE, "pilot.py"), "report", "--out", out, "--report", rep, "--n", "20"]).returncode in (0, 4) or sys.exit("pilot report crashed")
    print(open(rep).read()[:1500])
    # translate mode
    tlog, titems = os.path.join(d, "ja_tr.jsonl"), os.path.join(d, "ja_items.jsonl")
    tcmd = [sys.executable, os.path.join(HERE, "teacher.py"), "translate", "--url", f"http://<ip>:{port}", "--tok", a.tok,
            "--data", items, "--out", tlog, "--out-items", titems, "--workers", "4"]
    subprocess.run(tcmd + ["--limit", "10"], check=True); subprocess.run(tcmd, check=True)  # resume
    tl = [json.loads(l) for l in open(tlog)]; ti = [json.loads(l) for l in open(titems)]
    assert len(tl) == 20 and len({x["src_id"] for x in tl}) == 20
    assert 0 < sum(not x["numbers_ok"] for x in tl) and len(ti) == sum(x["numbers_ok"] for x in tl)
    assert all(x["id"].endswith(".ja") and x["lang"] == "ja" and x["question"]["instructions"].startswith("【訳】") for x in ti)
    subprocess.run(cmd[:9] + ["--data", titems, "--out", os.path.join(d, "ja_run.jsonl"), "--k", "2", "--workers", "4", "--no-a2"], check=True)
    print("translate: ", len(ti), "emitted of", len(tl))
    print("CALLS", CALLS)
    assert CALLS["bad_prog"] > 0, "fallback path not exercised"
    print("MOCK TEST OK", d)


if __name__ == "__main__":
    main()
