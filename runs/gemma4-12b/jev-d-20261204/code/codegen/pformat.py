"""Format P shared pieces: the instruction suffix, parsing a sample, appending facts to the state, the routed-range
numeric-token test, and the eval prompt exactly as train/student_probs.py builds it (same prompt.py, D1_PROMPT override)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
GRAMMAR_PATH = os.path.join(HERE, "grammar_p.gbnf")
_PROMPT_PATH = os.environ.get("D1_PROMPT", "/Users/hayato/atra-private/localai-20261026/hf/d1-base/prompt.py")
if not os.path.exists(_PROMPT_PATH):  # cloud fallback: the identical copy in train/
    _PROMPT_PATH = os.path.join(os.path.dirname(HERE), "prompt.py")
_spec = importlib.util.spec_from_file_location("d1prompt", _PROMPT_PATH)
P = importlib.util.module_from_spec(_spec); sys.modules["d1prompt"] = P; _spec.loader.exec_module(P)

# Fixed instruction suffix (appended to the user turn after the question). Explains the format only; no answer hints.
SUFFIX = (
    "Before the answer is chosen, you may write a short program that computes the quantities this question depends on.\n"
    "Reply in exactly this format:\n"
    "PLAN: <one line, at most 150 characters: what to compute>\n"
    "<1 to 6 lines, each `name = expression`>\n"
    "FACTS: <comma-separated names of the computed values to report>\n"
    "Expressions may use numbers copied from the text, earlier names, + - * / // % **, comparisons, and/or/not, "
    "`x if c else y`, [lists], round, abs, min, max, sum, len, sorted, days_between(d1, d2), add_days(d, n), date(y, m, d), "
    "pct(a, b) = a/b*100, minutes(\"HH:MM\") = minutes since midnight, hhmm(m) = time of day. No other functions, imports, "
    "loops or text.\n"
    "Every number must appear in the text (unit constants such as 7, 24, 60, 100, 365 are allowed). Report numbers, dates or "
    "times only: never true/false, never an option code or option name. Do not choose the answer.\n"
    "If no calculation helps, reply exactly: PLAN: none"
)

LINE_RE = re.compile(r"^([a-z_][a-z0-9_]{0,30}) = (.+)$")
FACTS_RE = re.compile(r"^FACTS: ([a-z_][a-z0-9_]{0,30}(?:, [a-z_][a-z0-9_]{0,30}){0,5})$")


def parse_program(text: str) -> dict:
    """Split a format-P sample. Returns {ok, none, plan, lines [(name, expr)], code, facts, err}. ok = shape of format P
    (G1 as text; the server's grammar guarantees it unless the sample was truncated)."""
    out = {"ok": False, "none": False, "plan": None, "lines": [], "code": "", "facts": [], "err": None}
    t = text.rstrip("\n")
    if t.strip() == "PLAN: none":
        out.update(ok=True, none=True, plan="none")
        return out
    rows = t.split("\n")
    if not rows[0].startswith("PLAN: ") or len(rows[0]) - 6 > 150:
        out["err"] = "no PLAN line"; return out
    out["plan"] = rows[0][6:]
    if len(rows) < 3:
        out["err"] = "too short"; return out
    m = FACTS_RE.match(rows[-1])
    if not m:
        out["err"] = "no FACTS line (truncated?)"; return out
    body = rows[1:-1]
    if not 1 <= len(body) <= 6:
        out["err"] = f"{len(body)} code lines"; return out
    for r in body:
        lm = LINE_RE.match(r)
        if not lm:
            out["err"] = f"bad line {r[:60]!r}"; return out
        out["lines"].append((lm.group(1), lm.group(2)))
    out["facts"] = list(dict.fromkeys(m.group(1).split(", ")))
    out["code"] = "\n".join(body)
    out["ok"] = True
    return out


def target_text(plan: str, code: str, facts: list[str]) -> str:
    return f"PLAN: {plan}\n{code}\nFACTS: {', '.join(facts)}"


def facts_block(rendered: list[tuple[str, str]]) -> str:
    return "[Computed facts]\n" + "\n".join(f"{n} = {v}" for n, v in rendered)


def append_facts(state, rendered: list[tuple[str, str]]):
    """The state with the facts appended (serving and A3/A4 use this one function)."""
    if isinstance(state, str):
        return f"{state}\n\n{facts_block(rendered)}"
    if isinstance(state, dict):
        return {**state, "computed_facts": [f"{n} = {v}" for n, v in rendered]}
    return f"{json.dumps(state, ensure_ascii=False)}\n\n{facts_block(rendered)}"


_NUMTOK = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}:\d{2}|\d+(?:[.,]\d+)*")


def numeric_token_count(state) -> int:
    """Number/date/time tokens in the state (the router's cheap regex: routed range needs >= 2)."""
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    return len(_NUMTOK.findall(unicodedata.normalize("NFKC", text)))


def item_text(r: dict) -> str:
    """Text whose numbers ground a program: the state, the question instructions and option descriptions."""
    st = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
    q = r["question"]
    opts = ""
    if isinstance(q.get("criteria"), dict):
        opts = "\n".join(f"{k}: {v}" for k, v in q["criteria"].items())
    elif isinstance(q.get("criteria"), list):
        opts = "\n".join(map(str, q["criteria"]))
    return f"{st}\n\n{q.get('instructions', '')}\n{opts}"


def user_text(tok, state, question) -> str:
    """Exactly student_probs.py's user turn."""
    qq = P.as_question(question)
    return f"{P.state_block(state, P.DEFAULT_STATE_STYLE)}\nQUESTION:\n{P.question_block(tok, qq)}"


def gold_index(question, expected) -> int:
    qq = P.as_question(question); e = str(expected)
    return (0 if e == "yes" else 1) if qq.type == "noul" else (int(e) if qq.type == "score" else list(qq.criteria).index(e))
