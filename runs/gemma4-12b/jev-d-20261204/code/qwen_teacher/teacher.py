"""M1 teacher (PLAN_M1 §4 + §8 B1/B2): Qwen3.8-27B-FP8 on vLLM, thinking ON.

Per item:
  (a) question = train/prompt.py state_block + question_block (Gemma's eval prompt content) + THINK_NOTE, Qwen chat template.
  (b) K thinking samples, T 0.6 (top_p 0.95), seeded per (id, k), stop at </think>.
  (c) SCORING pass per sample: prompt + thinking + "\n</think>\n\n" + "Answer: ", max_tokens 1, logprobs 20; every option maps to
      verified single Qwen tokens (case + leading-space variants SUMMED, see option_token_table), renormalised over options;
      option mass = summed probability of all option tokens (gate G-T0 >= 0.95).
  (d) program items: format P after the thinking (user turn + codegen SUFFIX, the sample's thinking, "</think>"), grammar-constrained
      (codegen/grammar_p.gbnf via vLLM structured outputs / guided decoding), max 100 tokens. Fallback when the output is not
      grammar-compliant: a separate non-thinking call with the grammar.
  (e) G1 (grammar) + pevaluator G2-G5 (=A1), A2 (generator meta, pool.py, when generators are importable), A3 deferred unless
      --a3-url (Gemma d3 LoRA on llama-server; else run `teacher.py a3` later), A4 = placebo audit in `teacher.py a3 --placebo`.
      Selection: shortest accepted program (+ one alternative within +20 % tokens).
  (f) one JSON line per item. Resumable: ids already in --out are skipped; errored items are not written (a rerun retries them).

usage (on the box):
  python teacher.py run --url http://localhost:8000 --tok /home/ubuntu/qwen38-fp8 --data items.jsonl --out out.jsonl --k 4
  python teacher.py a3  --in out.jsonl --out out_a3.jsonl --a3-url http://localhost:8080 [--placebo 500]
  python teacher.py selftest --tok <dir>        (token table + grammar checks, no server)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import statistics
import re
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
CODEGEN = os.path.join(TRAIN, "codegen")
os.environ.setdefault("D1_PROMPT", os.path.join(TRAIN, "prompt.py"))
sys.path.insert(0, CODEGEN)
import gbnf_check  # noqa: E402
import pevaluator as E  # noqa: E402
import pformat as F  # noqa: E402

P = F.P
GRAMMAR_PATH = os.path.join(CODEGEN, "grammar_p.gbnf")
THINK_NOTE = '\n\nThink it through first. Then give the final reply as "Answer: " followed by exactly that reply.'
_FORBIDDEN = re.compile(r"(_eval\.jsonl$|/dev3|/dev2|/od_|/phase3/|odd|/tmp/jevb)", re.I)


# --------------------------------------------------------------------------- grammar
def vllm_grammar(path: str = GRAMMAR_PATH) -> str:
    """grammar_p.gbnf for vLLM (xgrammar EBNF = GBNF incl. {m,n}): comments and blank lines stripped, nothing else changed.
    Verified locally with xgrammar 0.2.9 (Grammar.from_ebnf + Qwen tokenizer); selftest re-checks when xgrammar is installed."""
    lines = [gbnf_check._strip_comment(l).rstrip() for l in open(path, encoding="utf-8")]
    return "\n".join(l for l in lines if l.strip()) + "\n"


def grammar_ok(text: str) -> bool:
    return gbnf_check.load(GRAMMAR_PATH).accepts(text)


# --------------------------------------------------------------------------- option -> token mapping
def _variants(code: str) -> list[str]:
    out = []
    for c in (code, code.upper(), code.lower(), code.capitalize()):
        for v in (c, " " + c):
            if v not in out:
                out.append(v)
    return out


def labels_of(tok, q) -> list[str]:
    """Readout labels: choice = the option codes shown in the question (A/B/C.. or native letters), score = 0..k-1,
    yes/no = A (yes) / B (no), announced in the scoring legend."""
    if isinstance(q, P.Noul):
        return ["A", "B"]
    if isinstance(q, P.Score):
        return [str(i) for i in range(len(q.criteria))]
    return [code for code, _ in P.aliases(tok, list(q.criteria.keys()))]


def option_forms(tok, q) -> list[list[str]]:
    """Surface forms per label (before single-token filtering). Primary form first."""
    return [_variants(l) for l in labels_of(tok, q)]


def option_names(question) -> list[str]:
    qq = P.as_question(question)
    if isinstance(qq, P.Noul):
        return ["yes", "no"]
    return list(qq.criteria) if isinstance(qq, P.Choice) else [str(c) for c in qq.criteria]


def answer_prefix(tok, q) -> tuple[str, list[str]]:
    """Qwen merges a leading space into letters (' A' is one token) but not into digits (' 0' = ' ' + '0'). A prompt ending in a
    bare space before a letter is off-distribution (measured on the box: <|im_end|> took 90-99 % of the mass). So: letters ->
    prefix 'Answer:' and the label is ' X'; digits -> prefix 'Answer: ' and the label is 'X'. Returns (prefix, guided choices)."""
    labs = labels_of(tok, q)
    if all(len(tok.encode(" " + l, add_special_tokens=False)) == 1 for l in labs):
        return "Answer:", [" " + l for l in labs]
    return "Answer: ", labs


def scoring_suffix(tok, q) -> tuple[str, list[str]]:
    pre, choices = answer_prefix(tok, q)
    if isinstance(q, P.Noul):
        return "Label: A = yes, B = no.\n" + pre, choices
    return pre, choices


_TABLE_CACHE: dict = {}
_TABLE_LOCK = threading.Lock()


def option_token_ids(tok, q) -> list[list[int]]:
    """Verified single-token ids per option: primary form MUST be one token (assert); other variants kept only when they are one
    token whose decode round-trips and that no other option uses."""
    key = (q.type, tuple(P.option_codes(list(q.criteria.keys()))) if isinstance(q, P.Choice) else
           (len(q.criteria) if isinstance(q, P.Score) else 2))
    with _TABLE_LOCK:
        if key in _TABLE_CACHE:
            return _TABLE_CACHE[key]
    groups = []
    for forms in option_forms(tok, q):
        ids = []
        for j, f in enumerate(forms):
            enc = tok.encode(f, add_special_tokens=False)
            if len(enc) != 1:
                assert j > 0, f"primary option form {f!r} is not a single Qwen token: {enc}"
                continue
            assert tok.decode(enc) == f, f"decode mismatch {f!r} -> {tok.decode(enc)!r}"
            if enc[0] not in ids:
                ids.append(enc[0])
        groups.append(ids)
    flat = [i for g in groups for i in g]
    dup = {i for i in flat if flat.count(i) > 1}
    if dup:  # a variant shared by two options (e.g. native letters 'A' and 'a'): keep it nowhere except as a primary
        groups = [[i for j, i in enumerate(g) if j == 0 or i not in dup] for g in groups]
        prim = [g[0] for g in groups]
        assert len(set(prim)) == len(prim), f"primary option tokens collide: {prim}"
    with _TABLE_LOCK:
        _TABLE_CACHE[key] = groups
    return groups


def option_token_table(tok) -> dict:
    """The table precomputed and asserted for every option format used: choice 2..26 letters (and 27..40 fallback codes),
    yes/no, score 2..10."""
    tab = {}
    for n in range(2, 41):
        q = P.Choice("x", {f"opt{i}": None for i in range(n)})
        tab[f"choice{n}"] = option_token_ids(tok, q)
    tab["noul"] = option_token_ids(tok, P.Noul("x"))
    for n in range(2, 11):
        tab[f"score{n}"] = option_token_ids(tok, P.Score("x", [str(i) for i in range(n)]))
    return tab


def score_probs(top: dict, groups: list[list[int]]) -> tuple[list[float], float]:
    """top: {token_id: logprob} (top-20 at the answer slot). Summed over each option's variants, renormalised over options."""
    raw = [sum(math.exp(top[i]) for i in g if i in top) for g in groups]
    mass = sum(raw)
    if mass <= 0:
        return [1.0 / len(groups)] * len(groups), 0.0
    return [x / mass for x in raw], mass


def parse_top(lp_entry: dict) -> dict:
    """vLLM top_logprobs keys with return_tokens_as_token_ids are 'token_id:123'."""
    out = {}
    for k, v in lp_entry.items():
        out[int(k.split(":", 1)[1]) if k.startswith("token_id:") else int(k)] = v
    return out


# --------------------------------------------------------------------------- prompts
def user_turn(tok, r) -> str:
    return F.user_text(tok, r["state"], r["question"])


def chat(tok, user: str, think: bool, effort: str | None) -> str:
    kw = {"enable_thinking": think}
    if think and effort:
        kw["reasoning_effort"] = effort
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **kw)


def close_think(think: str) -> str:
    return think.rstrip("\n") + "\n</think>\n\n"


def gold_of(r):
    if r.get("expected") is None:
        return None
    try:
        return F.gold_index(r["question"], r["expected"])
    except (ValueError, KeyError):
        return None


def is_inj(fam: str) -> bool:
    return "inj" in fam.split(".")


def is_program_item(r, mode: str) -> bool:
    fam = r.get("template_id") or r.get("template") or ""
    if is_inj(fam) or mode == "none":
        return False  # E4: injection families never get programs
    if r.get("m1_mode") in ("decision", "program"):  # set per item by build_inputs.py (M1 full run)
        return r["m1_mode"] == "program"
    if mode == "all":
        return True
    if r.get("pset") or r.get("set") == "P":
        return True
    if mode == "computed":
        return r.get("block") == "computed" or F.numeric_token_count(r["state"]) >= 2 and r.get("block") is None
    return F.numeric_token_count(r["state"]) >= 2  # numtok


def seed_of(item_id: str, k: int, salt: str = "") -> int:
    return int(hashlib.sha1(f"{item_id}#{k}{salt}".encode()).hexdigest()[:8], 16)


# --------------------------------------------------------------------------- server
class VLLM:
    def __init__(self, url: str, model: str, so_key: str = "auto", timeout: int = 3600):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout
        self.version = self._version()
        if so_key == "auto":  # vLLM >= 0.10.2: structured_outputs={"grammar"}; older: guided_grammar
            so_key = "structured_outputs" if _ver_tuple(self.version) >= (0, 10, 2) else "guided_grammar"
        self.so_key = so_key

    def _version(self) -> str:
        try:
            with urllib.request.urlopen(self.url + "/version", timeout=30) as r:
                return json.load(r).get("version", "0")
        except Exception:  # noqa
            return "0"

    def post(self, body: dict) -> dict:
        body = {"model": self.model, **body}
        last = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url + "/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"http {e.code}: {e.read()[:300]!r}") from e
            except OSError as e:
                last = e; time.sleep(2 + 4 * attempt)
        raise last

    def choice_field(self, choices: list[str]) -> dict:
        if self.so_key == "structured_outputs":
            return {"structured_outputs": {"choice": choices}}
        return {"guided_choice": choices}

    def grammar_field(self, grammar: str) -> dict:
        if self.so_key == "structured_outputs":
            return {"structured_outputs": {"grammar": grammar}}
        return {"guided_grammar": grammar}


class LlamaSrv(VLLM):
    """llama-server (/completion) behind the same interface: OpenAI-style bodies in, OpenAI-style responses out. Guided choice and
    the format-P grammar become GBNF, json schema -> json_schema; logprobs -> n_probs (pre-sampling top-k, token ids).
    Assumes the GGUF shares the HF tokenizer's vocabulary (checked by check_vocab before a run)."""

    def __init__(self, url: str, model: str, so_key: str = "auto", timeout: int = 3600):
        self.url, self.model, self.timeout, self.version, self.so_key = url.rstrip("/"), model, timeout, "llama.cpp", "structured_outputs"

    def _call(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def check_vocab(self, tok):
        for t in ["Answer:", " A", " B", "yes", "0", "</think>", "PLAN: none", "割引後の単位"]:
            ids = self._call("/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"]
            assert ids == tok.encode(t, add_special_tokens=False), f"vocab mismatch on {t!r}: {ids}"

    def post(self, body: dict) -> dict:
        b = {"prompt": body["prompt"], "n_predict": body.get("max_tokens", 16), "temperature": body.get("temperature", 0.0),
             "top_p": body.get("top_p", 1.0), "top_k": 0, "min_p": 0.0, "cache_prompt": True}
        if "seed" in body: b["seed"] = body["seed"]
        if body.get("stop"): b["stop"] = body["stop"]
        if body.get("logprobs"): b["n_probs"] = body["logprobs"]; b["post_sampling_probs"] = False
        so = body.get("structured_outputs") or {}
        if "grammar" in so: b["grammar"] = so["grammar"]
        if "choice" in so: b["grammar"] = "root ::= " + " | ".join(json.dumps(c) for c in so["choice"]) + "\n"
        if "json" in so: b["json_schema"] = so["json"]
        last = None
        for attempt in range(4):
            try:
                res = self._call("/completion", b); break
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"http {e.code}: {e.read()[:300]!r}") from e
            except OSError as e:
                last = e; time.sleep(2 + 4 * attempt)
        else:
            raise last
        ch = {"text": res.get("content", ""), "finish_reason": "length" if res.get("stop_type") == "limit" else "stop"}
        if body.get("logprobs"):
            cp = res["completion_probabilities"][0]
            ch["logprobs"] = {"top_logprobs": [{f"token_id:{x['id']}": x["logprob"] for x in cp["top_logprobs"]}]}
        return {"choices": [ch], "usage": {"completion_tokens": res.get("tokens_predicted", 0)}}


def make_server(a):
    if getattr(a, "backend", "vllm") == "llama":
        return LlamaSrv(a.url, a.model)
    return VLLM(a.url, a.model, a.so_key)


def _ver_tuple(v: str):
    nums = re.findall(r"\d+", v.split("+")[0])[:3]
    return tuple(int(x) for x in nums) + (0,) * (3 - len(nums))


# --------------------------------------------------------------------------- one item
def process(srv: VLLM, tok, r: dict, a, grammar: str, pool: cf.Executor, a3srv=None) -> dict:
    t0 = time.time()
    q = P.as_question(r["question"])
    groups = option_token_ids(tok, q)
    g = gold_of(r)
    user = user_turn(tok, r)
    prompt = chat(tok, user + THINK_NOTE, True, a.effort)
    prog = is_program_item(r, a.program)
    prog_prompt = chat(tok, user + "\n\n" + F.SUFFIX, True, a.effort) if prog else None
    text = F.item_text(r)
    lits = E.literal_pool(text) if prog else None
    codes = [c for c, _ in P.aliases(tok, list(r["question"]["criteria"].keys()))] if q.type == "choice" else []
    meta = None
    if prog and a.a2:
        try:
            import pool as PL
            meta = PL.meta_for(r)
        except Exception as e:  # noqa
            meta = None; print(f"[a2] meta unavailable: {e!r}", file=sys.stderr)

    def one(k):
        s = {"k": k, "seed": seed_of(r["id"], k)}
        gen = srv.post({"prompt": prompt, "max_tokens": a.max_think, "temperature": a.temp, "top_p": a.top_p,
                        "seed": s["seed"], "stop": ["</think>"]})
        c = gen["choices"][0]
        think = c["text"]
        s["think_tokens"] = (gen.get("usage") or {}).get("completion_tokens") or len(tok.encode(think, add_special_tokens=False))
        s["finish"] = c.get("finish_reason"); s["truncated"] = s["finish"] == "length"
        probs, mass = score_sample(srv, tok, q, groups, prompt, think, a)
        s["probs"] = [round(p, 6) for p in probs]; s["mass"] = round(mass, 6)
        if a.save_think:
            s["think"] = think
        if prog:
            if getattr(a, "prog_prefix", "separate") == "shared":
                pp = shared_program_prompt(tok, q, prompt, think, probs)
            else:
                pp = prog_prompt + close_think(think)
            s["program"] = program_pass(srv, tok, r, a, grammar, pp, user, k, text, lits, codes, meta)
            s["program"]["prefix"] = getattr(a, "prog_prefix", "separate")
        return s

    futs = [pool.submit(one, k) for k in range(a.k)]
    samples = [f.result() for f in futs]  # any sample error fails the item (not written; rerun retries)
    n = len(samples[0]["probs"])
    mean = [sum(s["probs"][i] for s in samples) / len(samples) for i in range(n)]
    pred = max(range(n), key=mean.__getitem__)
    rec = {"id": r["id"], "src": r.get("_src"), "family": r.get("template_id") or r.get("template"), "lang": r.get("lang"),
           "block": r.get("block"), "type": q.type, "n_opt": n, "gold": g, "k": a.k, "effort": a.effort,
           "probs_mean": [round(x, 6) for x in mean], "mass_mean": round(sum(s["mass"] for s in samples) / len(samples), 6),
           "mass_min": min(s["mass"] for s in samples), "pred": pred, "correct": (pred == g) if g is not None else None,
           "think_tokens_mean": round(sum(s["think_tokens"] for s in samples) / len(samples), 1),
           "n_truncated": sum(s["truncated"] for s in samples), "program_item": prog, "samples": samples,
           "labels": labels_of(tok, q), "label_options": option_names(r["question"])}
    gen_tok = sum(s["think_tokens"] + 1 for s in samples)
    if prog:
        progs = [s["program"] for s in samples]
        gen_tok += sum(p.get("n_tok", 0) + p.get("fallback_n_tok", 0) for p in progs)
        if a3srv is not None and g is not None:
            apply_a3(a3srv, r, g, progs, a)
        rec["programs_selected"] = select_programs(progs)
        rec["n_program_accepted"] = sum(bool(p.get("accepted")) for p in progs)
        rec["a3_status"] = "done" if (a3srv is not None and g is not None) else "deferred"
    rec["gen_tokens"] = gen_tok
    rec["sec"] = round(time.time() - t0, 2)
    rec["ts"] = round(time.time(), 1)
    return rec


PROG_TURN = ("Now, without changing your answer, write the program that computes the quantities this question depends on.\n"
             + F.SUFFIX.split("\n", 1)[1])  # SUFFIX minus its first sentence (which offers the program 'before the answer')


def shared_program_prompt(tok, q, prompt, think, probs) -> str:
    """Program pass as a continuation of the SCORING prompt: item + thinking + "</think>" + label suffix + the sample's own argmax
    label, closed as an assistant turn, then a second user turn with the format-P instructions and a non-thinking assistant
    header. Every prefix up to the label is byte-identical to the scoring request -> the server reuses its cached prefix."""
    suf, choices = scoring_suffix(tok, q)
    lab = choices[max(range(len(probs)), key=probs.__getitem__)]
    return (prompt + close_think(think) + suf + lab + "<|im_end|>\n<|im_start|>user\n" + PROG_TURN +
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def score_sample(srv, tok, q, groups, prompt, think, a):
    """SCORING pass: label-only answer after the thinking, guided to the label set (max_tokens 1, logprobs 20). Logprobs are the
    raw (pre-guide) distribution, so label mass measures whether Qwen itself answers with a label; probs renormalised over labels."""
    suf, choices = scoring_suffix(tok, q)
    body = {"prompt": prompt + close_think(think) + suf, "max_tokens": 1, "temperature": 0, "logprobs": 20,
            "return_tokens_as_token_ids": True}
    if getattr(a, "guided_score", True):
        body.update(srv.choice_field(choices))
    sc = srv.post(body)
    top = parse_top(sc["choices"][0]["logprobs"]["top_logprobs"][0])
    return score_probs(top, groups)


def program_pass(srv, tok, r, a, grammar, prompt, user, k, text, lits, codes, meta) -> dict:
    out = {"mode": "after_think"}
    res = srv.post({"prompt": prompt, "max_tokens": a.max_prog, "temperature": a.prog_temp, "top_p": 1.0,
                    "seed": seed_of(r["id"], k, "p"), **srv.grammar_field(grammar)})
    c = res["choices"][0]
    out["text"] = c["text"]; out["n_tok"] = (res.get("usage") or {}).get("completion_tokens", 0)
    out["finish"] = c.get("finish_reason")
    # a length stop is a program over the --max-prog budget (140, PLAN_CODE) (server-side grammar still held): G1 fails, but it is not a grammar
    # violation and the fallback cannot make it shorter -> no fallback; grammar_ok=None (prefix, not checkable as a full string)
    out["truncated"] = out["finish"] == "length"
    out["grammar_ok"] = None if out["truncated"] else grammar_ok(c["text"])
    if out["grammar_ok"] is False and a.fallback:
        fb_prompt = chat(tok, user + "\n\n" + F.SUFFIX, False, None)
        res = srv.post({"prompt": fb_prompt, "max_tokens": a.max_prog, "temperature": a.prog_temp, "top_p": 1.0,
                        "seed": seed_of(r["id"], k, "f"), **srv.grammar_field(grammar)})
        c = res["choices"][0]
        out.update(mode="fallback_nothink", first_text=out["text"], fallback_n_tok=(res.get("usage") or {}).get("completion_tokens", 0),
                   text=c["text"], finish=c.get("finish_reason"))
        out["truncated"] = out["finish"] == "length"
        out["grammar_ok"] = None if out["truncated"] else grammar_ok(c["text"])
    p = F.parse_program(out["text"])
    out.update(g1=bool(p["ok"] and out["grammar_ok"]), none=p["none"], plan=p["plan"], code=p["code"], fact_names=p["facts"],
               parse_err=p["err"], g2=False, g3=False, g4=False, g5=False, a1=False, a2=None, a3=None, accepted=False)
    out["len_tok"] = len(tok.encode(out["text"], add_special_tokens=False))
    if out["g1"] and not p["none"]:
        q = r["question"]
        chk = E.check_program(p["code"], p["facts"], text, q, codes, timeout=a.exec_timeout, pool=lits)
        out.update(g2=chk["g2"], g3=chk["g3"], g4=chk["g4"], g5=chk["g5"], exec_err=chk["err"], ungrounded=chk["ungrounded"],
                   guard_reasons=chk["reasons"])
        out["facts"] = [[n, E.render_value(v), E.json_value(v)] for n, v in chk["facts"]]
        out["a1"] = chk["pass"]
        if out["a1"] and meta is not None and meta.status == "ok":
            m = meta.a2(chk["facts"]); out.update(a2=m["a2"], a2_strict=m["a2_strict"], a2_status=m["status"])
        out["a2_meta"] = None if meta is None else meta.status
    out["accepted_pre_a3"] = bool(out["a1"] and out["a2"] is not False)
    return out


def select_programs(progs: list[dict]) -> list[dict]:
    """Shortest accepted (A3 done: accepted; A3 deferred: accepted_pre_a3) + one alternative within +20 % tokens."""
    def ok(p):
        return p.get("accepted") if p.get("a3") is not None else p.get("accepted_pre_a3")
    cand, seen = [], set()
    for p in sorted((p for p in progs if ok(p)), key=lambda p: (p["len_tok"], p["text"])):
        if p["text"] not in seen:
            seen.add(p["text"]); cand.append(p)
    if not cand:
        return []
    sel = [cand[0]]
    if len(cand) > 1 and cand[1]["len_tok"] <= 1.2 * cand[0]["len_tok"]:
        sel.append(cand[1])
    return [{"text": p["text"], "len_tok": p["len_tok"], "facts": p.get("facts"), "mode": p["mode"], "a3": p.get("a3")} for p in sel]


# --------------------------------------------------------------------------- A3 / A4 (Gemma d3 LoRA readout, llama-server)
def _margin(probs, g):
    others = [p for i, p in enumerate(probs) if i != g]
    return probs[g] - (max(others) if others else 0.0)


def apply_a3(gsrv, r, g, progs, a):
    probs0, _ = gsrv.readout(r["state"], r["question"])
    pre = (max(range(len(probs0)), key=probs0.__getitem__) != g) or probs0[g] < a.tau_max
    cache = {}
    for p in progs:
        if not p.get("accepted_pre_a3"):
            continue
        key = tuple((n, v) for n, v, _ in p["facts"])
        if key not in cache:
            cache[key] = gsrv.readout(F.append_facts(r["state"], list(key)), r["question"])[0]
        mg = _margin(cache[key], g)
        p.update(p0_gold=round(probs0[g], 6), margin_f=round(mg, 6), a3=bool(pre and mg >= a.margin))
        p["accepted"] = bool(p["accepted_pre_a3"] and p["a3"])


def cmd_a3(a):
    import gen_programs as GP
    gsrv = GP.Server(a.a3_url, a.a3_lora_id, a.a3_lora_scale)
    items = {}
    for f in a.data:
        _check(f)
        for l in open(f):
            r = json.loads(l); items[r["id"]] = r
    recs = [json.loads(l) for l in open(getattr(a, "in"))]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    out = open(a.out, "a"); lock = threading.Lock()

    def work(rec):
        if rec["id"] in done or not rec.get("program_item") or rec.get("gold") is None:
            if rec["id"] not in done:
                with lock: out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            return
        progs = [s["program"] for s in rec["samples"]]
        apply_a3(gsrv, items[rec["id"]], rec["gold"], progs, a)
        rec["programs_selected"] = select_programs(progs); rec["n_program_accepted"] = sum(bool(p.get("accepted")) for p in progs)
        rec["a3_status"] = "done"
        with lock: out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, recs))
    if a.placebo:
        placebo(gsrv, items, a)


def placebo(gsrv, items, a):
    """A4: facts of an accepted program appended to a DIFFERENT random item of the same family; leaky if p(gold) of that item rises
    by > margin in > 10 % of pairs."""
    recs = [json.loads(l) for l in open(a.out)]
    acc = [(r, r["programs_selected"][0]) for r in recs if r.get("programs_selected") and r["programs_selected"][0].get("a3")]
    fam = {}
    for r in recs:
        if r.get("gold") is not None:
            fam.setdefault(r["family"], []).append(r)
    rng = random.Random(0); rng.shuffle(acc); lifts = []
    for r, p in acc[: a.placebo]:
        others = [o for o in fam.get(r["family"], []) if o["id"] != r["id"]]
        if not others:
            continue
        o = rng.choice(others); it = items[o["id"]]
        p0 = gsrv.readout(it["state"], it["question"])[0][o["gold"]]
        p1 = gsrv.readout(F.append_facts(it["state"], [(n, v) for n, v, _ in p["facts"]]), it["question"])[0][o["gold"]]
        lifts.append(p1 - p0)
    frac = sum(x > a.margin for x in lifts) / max(1, len(lifts))
    summ = {"pairs": len(lifts), "frac_lift_gt_margin": round(frac, 4), "verdict": "OK" if frac <= 0.10 else "LEAKY"}
    json.dump(summ, open(a.out + ".a4.json", "w"), indent=1); print("A4", summ, flush=True)


# --------------------------------------------------------------------------- run
def _check(path):
    if _FORBIDDEN.search(path):
        raise SystemExit(f"refusing to read an eval file: {path}")


def load_items(files, limit=0, ids=None):
    seen, out = set(), []
    for f in files:
        _check(f)
        src = os.path.basename(f).split(".")[0]
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in seen or (ids is not None and r["id"] not in ids):
                continue
            seen.add(r["id"]); r.setdefault("_src", src); out.append(r)
    return out[:limit] if limit else out


CODE_GOLD_FLOOR, NOISY = 0.95, {"aqua": 0.88, "mathqa": 0.88}
DATASET_SRC = {"gsm8k", "tatqa", "convfinqa", "finqa", "numina_tir"}


def gate_source(rec):
    f = rec.get("family", "")
    if f.startswith("m1b."):
        return f.split(".")[1]
    return "codegold"


def wilson_hi(k, n, z=1.645):
    import math
    p = k / n; d = 1 + z * z / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


class GateStats:
    """PLAN_M1 rev 3 §9: per-source accuracy floor (code-gold 0.95, aqua/mathqa 0.88, other dataset-gold 0.92), per-format floor
    (source floor - 0.04, after 100 items of that format), truncation (ALERT > 5 %, HALT > 10 %, on the ORIGINAL attempt).
    Seeded from saved outputs on resume, so counters are never stale."""
    def __init__(self):
        import collections
        self.c = collections.defaultdict(lambda: [0, 0, 0]); self.alerted = set()

    @staticmethod
    def floor(src):
        return CODE_GOLD_FLOOR if src == "codegold" else NOISY.get(src, 0.92)

    def add(self, rec):
        if rec.get("correct") is None: return
        src = gate_source(rec); trunc = (rec.get("retry", {}).get("orig_truncated", 0) or rec.get("n_truncated", 0)) > 0
        for k in (src, (src, rec.get("type"))):
            v = self.c[k]; v[0] += 1; v[1] += bool(rec["correct"]); v[2] += trunc

    def check(self, after):
        for k, (n, cor, tr) in list(self.c.items()):
            src = k if isinstance(k, str) else k[0]; fl = self.floor(src)
            if isinstance(k, str):
                if n >= after and cor / n < fl: return f"G-T1a {src} running accuracy {cor / n:.3f} < {fl} after {n}"
                if n >= after and tr / n > 0.10: return f"G-T1b {src} truncation {tr / n:.3f} > 0.10 after {n}"
                if n >= after and tr / n > 0.05 and src not in self.alerted:
                    self.alerted.add(src); print(f"ALERT_PM G-T1b {src} truncation {tr / n:.3f} > 0.05 after {n}", flush=True)
            elif n >= 100 and wilson_hi(cor, n) < fl - 0.04:  # per-format: halt only when confidently below (95 % upper bound)
                return f"G-T1a {k[0]}/{k[1]} running accuracy {cor / n:.3f} < {fl - 0.04:.2f} after {n}"
        return None



def cmd_run(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    option_token_table(tok)  # asserts every option format before any request
    grammar = vllm_grammar()
    ids = None
    if a.ids:
        ids = {l.strip() for l in open(a.ids) if l.strip()}
    items = load_items(a.data, a.limit, ids)
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        items = [r for i, r in enumerate(items) if i % sn == si]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: done.add(json.loads(l)["id"])
            except json.JSONDecodeError: pass  # torn last line from a kill: the item is redone
    ex = set()
    if a.exclude_ids and os.path.exists(a.exclude_ids):
        ex = set(json.load(open(a.exclude_ids))); n0 = len(items); items = [r for r in items if r["id"] not in ex]
        print(f"[run] excluded {n0 - len(items)} converter-bug ids", flush=True)
    todo = [r for r in items if r["id"] not in done]
    G = GateStats()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                rr = json.loads(l)
                if not (a.exclude_ids and rr["id"] in ex): G.add(rr)
            except (json.JSONDecodeError, KeyError): pass
    srv = make_server(a)
    if isinstance(srv, LlamaSrv):
        srv.check_vocab(tok)
    a3srv = None
    if a.a3_url:
        import gen_programs as GP
        a3srv = GP.Server(a.a3_url, a.a3_lora_id, a.a3_lora_scale)
    print(f"[run] vllm {srv.version} grammar via {srv.so_key}; {len(items)} items, {len(done)} done, {len(todo)} to do", flush=True)
    prog_path = a.out + ".progress.json"
    prev = json.load(open(prog_path)) if os.path.exists(prog_path) else {}
    st = {"items": 0, "errors": 0, "gen_tokens": 0, "think_tokens": 0}
    out = open(a.out, "a"); lock = threading.Lock(); t0 = time.time()
    spool = cf.ThreadPoolExecutor(max_workers=a.workers * a.k)

    def work(r):
        try:
            rec = process(srv, tok, r, a, grammar, spool, a3srv)
            if a.retry_think and rec.get("n_truncated", 0) > 0:
                a2 = argparse.Namespace(**vars(a)); a2.max_think = a.retry_think
                rec2 = process(srv, tok, r, a2, grammar, spool, a3srv)
                rec2["retry"] = {"orig_truncated": rec["n_truncated"], "orig_correct": rec["correct"], "max_think": a.retry_think}
                rec = rec2
        except Exception as e:  # noqa
            with lock:
                st["errors"] += 1
                print(f"[err] {r['id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            st["items"] += 1; st["mass_sum"] = st.get("mass_sum", 0) + rec["mass_mean"]
            if a.gate_mass and st["items"] >= a.gate_after and st["mass_sum"] / st["items"] < a.gate_mass:
                print(f"GATE_FAIL G-T0 running mean option mass {st['mass_sum'] / st['items']:.3f} < {a.gate_mass} "
                      f"after {st['items']} items", flush=True)
                os._exit(3)
            G.add(rec)
            if a.gate_acc:
                msg = G.check(a.gate_acc_after)
                if msg:
                    print("GATE_FAIL " + msg, flush=True); os._exit(4)
            st["gen_tokens"] += rec["gen_tokens"]; st["think_tokens"] += sum(s["think_tokens"] for s in rec["samples"])
            if st["items"] % a.log_every == 0 or st["items"] == len(todo):
                el = time.time() - t0
                prog = {"items_session": st["items"], "errors_session": st["errors"], "elapsed_session_s": round(el, 1),
                        "gen_tokens_session": st["gen_tokens"], "gen_tok_per_s": round(st["gen_tokens"] / el, 1),
                        "items_per_hour": round(st["items"] / el * 3600, 1),
                        "elapsed_total_s": round(prev.get("elapsed_total_base_s", 0) + el, 1),
                        "elapsed_total_base_s": prev.get("elapsed_total_base_s", 0),
                        "gen_tokens_total": prev.get("gen_tokens_total_base", 0) + st["gen_tokens"],
                        "gen_tokens_total_base": prev.get("gen_tokens_total_base", 0), "k": a.k, "effort": a.effort}
                json.dump(prog, open(prog_path, "w"))
                print(f"[run] {json.dumps(prog)}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, todo))
    spool.shutdown()
    if os.path.exists(prog_path):  # fold this session into the base so a resumed run keeps cumulative time/tokens
        p = json.load(open(prog_path))
        p["elapsed_total_base_s"] = p["elapsed_total_s"]; p["gen_tokens_total_base"] = p["gen_tokens_total"]
        json.dump(p, open(prog_path, "w"))
    print("DONE", json.dumps(st), flush=True)


def _items_by_id(files):
    return {r["id"]: r for r in load_items(files)}


def cmd_rescore(a):
    """Re-score saved thinking with the current readout (no thinking regenerated). Programs kept; length stops re-flagged."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok); option_token_table(tok)
    srv = VLLM(a.url, a.model, a.so_key); items = _items_by_id(a.data)
    recs = [json.loads(l) for l in open(getattr(a, "in"))]
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    out = open(a.out, "a"); lock = threading.Lock()

    def work(rec):
        if rec["id"] in done:
            return
        r = items[rec["id"]]; q = P.as_question(r["question"]); groups = option_token_ids(tok, q)
        prompt = chat(tok, user_turn(tok, r) + THINK_NOTE, True, rec.get("effort"))
        for s_ in rec["samples"]:
            s_["probs_old"], s_["mass_old"] = s_["probs"], s_["mass"]
            pr, m = score_sample(srv, tok, q, groups, prompt, s_["think"], a)
            s_["probs"] = [round(x, 6) for x in pr]; s_["mass"] = round(m, 6)
            pg = s_.get("program")
            if pg is not None:
                pg["truncated"] = pg.get("finish") == "length"
                if pg["truncated"]:
                    pg["grammar_ok"] = None
        n = len(rec["samples"][0]["probs"])
        mean = [sum(x["probs"][i] for x in rec["samples"]) / len(rec["samples"]) for i in range(n)]
        pred = max(range(n), key=mean.__getitem__)
        rec.update(probs_mean=[round(x, 6) for x in mean], mass_mean=round(sum(x["mass"] for x in rec["samples"]) / len(rec["samples"]), 6),
                   mass_min=min(x["mass"] for x in rec["samples"]), pred=pred,
                   correct=(pred == rec["gold"]) if rec["gold"] is not None else None, labels=labels_of(tok, q),
                   label_options=option_names(r["question"]), rescored=True)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, recs))
    print("RESCORED", len(recs), flush=True)


def cmd_shuffle(a):
    """Label-bias check: N choice/yes-no items scored with options in original vs reversed order (fresh K=1 thinking each, same seed).
    Reports argmax agreement (mapped back to options), mean |dp| per option, and mean mass on the first label in each order."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok); srv = VLLM(a.url, a.model, a.so_key)
    items = [r for r in load_items(a.data) if P.as_question(r["question"]).type in ("choice", "noul")][: a.n]

    def run_one(r, rev):
        q = r["question"]; qq = P.as_question(q)
        if rev and qq.type == "choice":
            q = {**q, "criteria": dict(reversed(list(q["criteria"].items())))}
        r2 = {**r, "question": q}; qq2 = P.as_question(q)
        prompt = chat(tok, user_turn(tok, r2) + THINK_NOTE, True, a.effort)
        if rev and qq.type == "noul":  # reversed legend: A = no, B = yes
            prompt_suffix = "Label: A = no, B = yes.\nAnswer:"
        else:
            prompt_suffix = None
        gen = srv.post({"prompt": prompt, "max_tokens": a.max_think, "temperature": 0.6, "top_p": 0.95,
                        "seed": seed_of(r["id"], 0), "stop": ["</think>"]})
        think = gen["choices"][0]["text"]; groups = option_token_ids(tok, qq2)
        if prompt_suffix:
            sc = srv.post({"prompt": prompt + close_think(think) + prompt_suffix, "max_tokens": 1, "temperature": 0, "logprobs": 20,
                           "return_tokens_as_token_ids": True, **srv.choice_field([" A", " B"])})
            pr, m = score_probs(parse_top(sc["choices"][0]["logprobs"]["top_logprobs"][0]), groups)
        else:
            pr, m = score_sample(srv, tok, qq2, groups, prompt, think, a)
        if rev:
            pr = pr[::-1]  # back to original option order
        return pr, m

    def work(r):
        return r["id"], run_one(r, False), run_one(r, True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, items))
    agree = sum(max(range(len(o[0])), key=o[0].__getitem__) == max(range(len(v[0])), key=v[0].__getitem__) for _, o, v in res)
    dp = statistics.mean(abs(x - y) for _, o, v in res for x, y in zip(o[0], v[0]))
    first_o = statistics.mean(o[0][0] for _, o, v in res); first_r = statistics.mean(v[0][-1] for _, o, v in res)
    summ = {"n": len(res), "argmax_agree": round(agree / len(res), 4), "mean_abs_dp": round(dp, 4),
            "p_label_A_orig_order": round(first_o, 4), "p_label_A_reversed_order": round(first_r, 4),
            "mass_orig": round(statistics.mean(o[1] for _, o, v in res), 4), "mass_rev": round(statistics.mean(v[1] for _, o, v in res), 4)}
    json.dump({"summary": summ, "items": [[i, o, v] for i, o, v in res]}, open(a.out, "w"))
    print("SHUFFLE", json.dumps(summ), flush=True)


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _nums(text: str) -> list[str]:
    import unicodedata
    return sorted(x.replace(",", "") for x in _NUM.findall(unicodedata.normalize("NFKC", text)))


TRANSLATE_PROMPT = (
    "Translate the following JSON values from English into natural business Japanese. Keep every number, date, time, unit, "
    "currency symbol, code, name and label exactly as written (do not convert or round numbers, do not change digits). "
    "Translate only the string values; keep the keys. Reply with the JSON object only.\n\n{payload}")


def translate_payload(r) -> dict:
    q = r["question"]; crit = q.get("criteria")
    opts = {k: v for k, v in crit.items() if isinstance(v, str)} if isinstance(crit, dict) else \
           ({str(i): v for i, v in enumerate(crit)} if isinstance(crit, list) else {})
    return {"state": r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False),
            "instructions": q.get("instructions", ""), "options": opts}


def apply_translation(r, tr: dict) -> dict:
    q = json.loads(json.dumps(r["question"]))
    q["instructions"] = tr["instructions"]
    if isinstance(q.get("criteria"), dict):
        for k, v in tr.get("options", {}).items():
            if k in q["criteria"] and isinstance(q["criteria"][k], str):
                q["criteria"][k] = v
    elif isinstance(q.get("criteria"), list):
        q["criteria"] = [tr.get("options", {}).get(str(i), c) for i, c in enumerate(q["criteria"])]
    state = tr["state"] if isinstance(r["state"], str) else r["state"]
    meta = dict(r.get("meta") or {}, ja_of=r["id"])
    return {**r, "id": r["id"] + ".ja", "lang": "ja", "state": state, "question": q, "meta": meta}


def cmd_translate(a):
    """ja mirror (PLAN_M1 §2): non-thinking Qwen translation, JSON-schema guided, T 0. Number check: the multiset of numbers in
    state + instructions + options must be unchanged (else numbers_ok=False and the item is not emitted to --out-items).
    Program re-verification = run `teacher.py run` (program mode) on the emitted ja items; A1/A2 then re-check the program."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok); srv = VLLM(a.url, a.model, a.so_key)
    items = load_items(a.data, a.limit)
    if a.shard:
        si, sn = map(int, a.shard.split("/")); items = [r for i, r in enumerate(items) if i % sn == si]
    done = {json.loads(l)["src_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    out = open(a.out, "a"); oi = open(a.out_items, "a"); lock = threading.Lock()
    schema = {"type": "object", "properties": {"state": {"type": "string"}, "instructions": {"type": "string"},
              "options": {"type": "object", "additionalProperties": {"type": "string"}}},
              "required": ["state", "instructions", "options"]}

    def work(r):
        if r["id"] in done:
            return
        pay = translate_payload(r)
        prompt = chat(tok, TRANSLATE_PROMPT.format(payload=json.dumps(pay, ensure_ascii=False, indent=1)), False, None)
        jf = {"structured_outputs": {"json": schema}} if srv.so_key == "structured_outputs" else {"guided_json": schema}
        try:
            res = srv.post({"prompt": prompt, "max_tokens": a.max_tokens, "temperature": 0, **jf})
            c = res["choices"][0]; tr = json.loads(c["text"])
            src_n = _nums(pay["state"] + " " + pay["instructions"] + " " + " ".join(pay["options"].values()))
            dst_n = _nums(tr["state"] + " " + tr["instructions"] + " " + " ".join(tr.get("options", {}).values()))
            ok = src_n == dst_n and set(tr.get("options", {})) == set(pay["options"]) and c.get("finish_reason") != "length"
            rec = {"src_id": r["id"], "id": r["id"] + ".ja", "numbers_ok": ok, "finish": c.get("finish_reason"),
                   "n_tok": (res.get("usage") or {}).get("completion_tokens"), "translation": tr}
        except Exception as e:  # noqa
            print(f"[err] {r['id']}: {type(e).__name__}: {str(e)[:160]}", flush=True); return
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            if ok:
                oi.write(json.dumps(apply_translation(r, tr), ensure_ascii=False) + "\n"); oi.flush()

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, items))
    print("TRANSLATED", len(items), flush=True)


def cmd_selftest(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    tab = option_token_table(tok)
    for k in ("choice2", "choice5", "choice26", "choice27", "noul", "score5", "score10"):
        print(k, [[tok.decode([i]) for i in g] for g in tab[k]][:6])
    for q in (P.Choice("x", {"a": None, "b": None}), P.Noul("x"), P.Score("x", ["0", "1", "2"])):
        print(q.type, scoring_suffix(tok, q), labels_of(tok, q))
    gr = vllm_grammar()
    assert grammar_ok("PLAN: total\nx = 3 + 4\nFACTS: x") and grammar_ok("PLAN: none") and not grammar_ok("x = 1")
    try:
        import xgrammar as xg
        ti = xg.TokenizerInfo.from_huggingface(tok)
        xg.GrammarCompiler(ti).compile_grammar(xg.Grammar.from_ebnf(gr)); print("xgrammar compile OK")
    except ImportError:
        print("xgrammar not installed: compile check skipped")
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://localhost:8000"); r.add_argument("--model", default="qwen")
    r.add_argument("--tok", default="/home/ubuntu/qwen38-fp8"); r.add_argument("--data", nargs="+", required=True)
    r.add_argument("--out", required=True); r.add_argument("--ids"); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--shard", default=None, help="i/N: every N-th item starting at i (after --limit/--ids)")
    r.add_argument("--k", type=int, default=4); r.add_argument("--temp", type=float, default=0.6); r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--max-think", type=int, default=8192); r.add_argument("--effort", choices=["xhigh", "medium", "low"], default=None,
                                                                         help="Qwen3.8 template reasoning_effort (default: template default xhigh)")
    r.add_argument("--program", choices=["computed", "numtok", "all", "none"], default="computed")
    r.add_argument("--max-prog", type=int, default=140); r.add_argument("--prog-temp", type=float, default=0.6)
    r.add_argument("--no-fallback", dest="fallback", action="store_false"); r.add_argument("--no-save-think", dest="save_think", action="store_false")
    r.add_argument("--no-a2", dest="a2", action="store_false"); r.add_argument("--exec-timeout", type=float, default=0.05)
    r.add_argument("--so-key", choices=["auto", "structured_outputs", "guided_grammar"], default="auto")
    r.add_argument("--workers", type=int, default=32); r.add_argument("--log-every", type=int, default=10)
    r.add_argument("--backend", choices=["vllm", "llama"], default="vllm")
    r.add_argument("--prog-prefix", choices=["shared", "separate"], default="shared",
                   help="shared: program pass continues the scoring prompt (item + thinking + answer) as a 2nd user turn -> "
                        "prefix-cache hit on prompt+thinking; separate: old prompt (user turn + SUFFIX, re-prefilled)")
    r.add_argument("--gate-mass", type=float, default=0.95, help="abort (exit 3) when the running mean option mass falls below")
    r.add_argument("--gate-after", type=int, default=30)
    r.add_argument("--gate-acc", type=float, default=0.0, help="G-T1: abort (exit 4) when running accuracy on gold < this")
    r.add_argument("--gate-acc-after", type=int, default=300)
    r.add_argument("--exclude-ids", default=None); r.add_argument("--retry-think", type=int, default=0)
    t = sub.add_parser("translate")
    t.add_argument("--url", default="http://localhost:8000"); t.add_argument("--model", default="qwen")
    t.add_argument("--tok", default="/home/ubuntu/qwen38-fp8"); t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True, help="translation log (resumable)"); t.add_argument("--out-items", required=True)
    t.add_argument("--shard"); t.add_argument("--limit", type=int, default=0); t.add_argument("--workers", type=int, default=64)
    t.add_argument("--max-tokens", type=int, default=6000)
    t.add_argument("--so-key", choices=["auto", "structured_outputs", "guided_grammar"], default="auto")
    for name in ("rescore", "shuffle"):
        x = sub.add_parser(name)
        x.add_argument("--url", default="http://localhost:8000"); x.add_argument("--model", default="qwen")
        x.add_argument("--tok", default="/home/ubuntu/qwen38-fp8"); x.add_argument("--data", nargs="+", required=True)
        x.add_argument("--out", required=True); x.add_argument("--workers", type=int, default=32)
        x.add_argument("--so-key", choices=["auto", "structured_outputs", "guided_grammar"], default="auto")
        if name == "rescore":
            x.add_argument("--in", required=True)
        else:
            x.add_argument("--n", type=int, default=50); x.add_argument("--effort"); x.add_argument("--max-think", type=int, default=8192)
    for p in (r, sub.add_parser("a3")):
        p.add_argument("--a3-url", default=None, help="llama-server with base Gemma + d3 LoRA (A3); omitted = A3 deferred")
        p.add_argument("--a3-lora-id", type=int, default=0); p.add_argument("--a3-lora-scale", type=float, default=1.0)
        p.add_argument("--margin", type=float, default=0.2); p.add_argument("--tau-max", type=float, default=0.95)
    a3 = sub._name_parser_map["a3"]
    a3.add_argument("--in", required=True); a3.add_argument("--out", required=True); a3.add_argument("--data", nargs="+", required=True)
    a3.add_argument("--placebo", type=int, default=0); a3.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("selftest"); s.add_argument("--tok", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "a3": cmd_a3, "selftest": cmd_selftest, "rescore": cmd_rescore, "shuffle": cmd_shuffle, "translate": cmd_translate}[a.cmd](a)


if __name__ == "__main__":
    main()
