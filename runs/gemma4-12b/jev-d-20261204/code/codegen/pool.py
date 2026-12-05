"""C1 training pool, CAP-200 slice, and generator-meta quantities for acceptance rule A2.

Pool = d-20261204/teacher_all.jsonl + p3t/p3_all.jsonl + b_clean.jsonl, deduped by id (first occurrence wins, in that order).
Eval files are never opened (assert below).

A2 meta. The stored `meta` of P3 / Phase-B items holds only the generator seed (+ core_state, padding); the quantities live in the
generator. They are recovered exactly as codegen_probe/probe_lib.py does: re-run the template with the stored seed and capture its
locals (verified: regenerated state == stored core_state and expected == stored expected; else meta_status = "regen_mismatch",
treated like "no meta"). Items whose template has no generator or no seed (most of teacher_all) -> meta_status = "none".

MATCH RULE (names first, value equality when names differ):
  meta quantities Q = every int/float (not bool) reachable in the generator locals (through lists/tuples/sets/dict keys+values,
  depth <= 5), every date (and ISO "YYYY-MM-DD" string), every "HH:MM" string (as minutes since midnight), plus the probe's
  gold-fact quantities (probe_lib.gold_facts: per-skill capacity/demand sums, etc.) where the template has them.
  NAMED quantities N = scalar numeric/date locals whose name has >= 3 characters and is NOT assigned inside a loop / as a loop
  target in the template source (loop leftovers such as `cap` = capacity of the LAST skill are not a quantity of the item).
  For each fact (name, x):
    1. name match: the fact name equals a name in N -> VERIFIED if x matches that value, else CONTRADICTED;
    2. otherwise value match: x matches some q in Q -> VERIFIED;
    3. otherwise UNMATCHED (the fact does not name a meta quantity, e.g. an intermediate the generator never stores).
  "x matches q": |x - q| <= 1e-6 * max(1, |q|) (relative 1e-6), also x == 100*q or x == q/100 (percent vs fraction of the
  same quantity); a date fact must equal the date; an HH:MM fact is compared as minutes; a list fact matches iff every
  element does.
  A2 (used for acceptance) = no fact CONTRADICTED and at least one fact VERIFIED.
  A2_strict (reported; build_sft --a2-strict) = every fact VERIFIED.
"""
from __future__ import annotations

import ast
import bisect
import inspect
import collections
import datetime as dt
import functools
import json
import os
import random
import re
import sys
import textwrap
import threading
from decimal import Decimal

TRAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TRAIN)
POOL_FILES = [f"{TRAIN}/runs/jev/d-20261204/teacher_all.jsonl", f"{TRAIN}/runs/jev/p3t/p3_all.jsonl", f"{TRAIN}/runs/jev/b_clean.jsonl"]
CAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cap200_ids.json")
_FORBIDDEN = re.compile(r"(_eval\.jsonl$|/dev3|/dev2|/od_|/phase3/|odd|/tmp/jevb)", re.I)
# computation families for CAP-200: all P3 train families + the Phase-B computation templates (as in codegen_probe)
B_COMPUTE = ["b.router.budget_gate", "b.router.cheapest_fit", "b.usecase.plan_pick", "b.usecase.ai_suit", "b.score.vendor",
             "b.noul.docs_sufficient", "b.noul.log_claim", "b.usecase.scope"]


def _check_path(p: str) -> None:
    if _FORBIDDEN.search(p):
        raise SystemExit(f"refusing to read an eval file: {p}")


def load_pool(files=None) -> list[dict]:
    seen, out = set(), []
    for path in files or POOL_FILES:
        _check_path(path)
        src = os.path.basename(path).split(".")[0]
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            r["_src"] = src
            out.append(r)
    return out


def family(r: dict) -> str:
    return r.get("template_id") or r.get("template") or "?"


def make_cap200(pool: list[dict], n: int = 200, seed: int = 0) -> list[str]:
    """200 ids stratified over computation families of P3 + Phase-B (seed 0): equal share per family (remainder to families
    in a seeded random order), ~40 % ja within a family when available (as the probe)."""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for r in pool:
        t = family(r)
        if (t.startswith("p3.") or t in B_COMPUTE) and (r.get("meta") or {}).get("seed") is not None:
            by[t].append(r)
    fams = sorted(by)
    base, rem = divmod(n, len(fams))
    extra = set(rng.sample(fams, rem))
    ids = []
    for t in fams:
        k = base + (t in extra)
        ja = sorted((r for r in by[t] if r.get("lang") == "ja"), key=lambda r: r["id"])
        en = sorted((r for r in by[t] if r.get("lang") != "ja"), key=lambda r: r["id"])
        rng.shuffle(ja); rng.shuffle(en)
        n_ja = min(len(ja), round(k * 0.4))
        pick = ja[:n_ja] + en[: k - n_ja]
        if len(pick) < k:
            pick += ja[n_ja:n_ja + k - len(pick)]
        ids += [r["id"] for r in pick]
    return ids


def cap200_ids(pool=None) -> set:
    if not os.path.exists(CAP_PATH):
        ids = make_cap200(pool or load_pool())
        json.dump({"seed": 0, "n": len(ids), "rule": "stratified over P3 + Phase-B computation families, ~40% ja", "ids": ids},
                  open(CAP_PATH, "w"), indent=1)
    return set(json.load(open(CAP_PATH))["ids"])


# --------------------------------------------------------------------------- generator meta
_GENS = {}
_LOCK = threading.Lock()  # probe_lib.regen captures locals through a module global


def _gens():
    if "fns" not in _GENS:
        for d in ("gen", "gen_p3", "gen_b"):  # probe_lib hardcodes the Mac ROOT; make the generators importable anywhere
            sys.path.append(f"{ROOT}/{d}")
        sys.path.insert(0, f"{TRAIN}/runs/jev/codegen_probe")
        import probe_lib  # noqa
        _GENS["lib"] = probe_lib
        try:
            _GENS["fns"] = probe_lib._load_gens()
        except Exception as e:  # generators unavailable (e.g. not shipped to the cloud box)
            print(f"[pool] generators unavailable: {e!r}", file=sys.stderr)
            _GENS["fns"] = {}
    return _GENS["lib"], _GENS["fns"]


_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _flatten(x, nums, dates, depth=0, budget=[0]):
    if depth > 5 or budget[0] > 20000:
        return
    budget[0] += 1
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        if x == x and abs(x) < 1e15:
            nums.append(float(x))
    elif isinstance(x, Decimal):
        nums.append(float(x))
    elif isinstance(x, dt.datetime):
        dates.add(x.date()); nums.append(x.hour * 60 + x.minute)
    elif isinstance(x, dt.date):
        dates.add(x)
    elif isinstance(x, str):
        if _HHMM.match(x):
            h, m = x.split(":"); nums.append(int(h) * 60 + int(m))
        elif _ISO.match(x):
            try: dates.add(dt.date.fromisoformat(x))
            except ValueError: pass
    elif isinstance(x, dict):
        for k, v in x.items():
            _flatten(k, nums, dates, depth + 1, budget); _flatten(v, nums, dates, depth + 1, budget)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            _flatten(v, nums, dates, depth + 1, budget)


class Meta:
    def __init__(self, status: str, nums=(), dates=(), named=None):
        self.status = status
        self.nums = sorted(set(nums))
        self.dates = set(dates)
        self.named = named or {}

    def _has(self, x: float) -> bool:
        tol = 1e-6 * max(1.0, abs(x))
        i = bisect.bisect_left(self.nums, x - tol)
        return i < len(self.nums) and self.nums[i] <= x + tol

    def verify(self, v) -> bool:
        if isinstance(v, bool):
            return False
        if isinstance(v, (int, float, Decimal)):
            x = float(v)
            return self._has(x) or self._has(x / 100) or self._has(x * 100)
        if isinstance(v, dt.date):
            return v in self.dates
        if isinstance(v, str) and _HHMM.match(v):
            h, m = v.split(":"); return self._has(int(h) * 60 + int(m))
        if isinstance(v, list):
            return bool(v) and all(self.verify(x) for x in v)
        return False

    def match_one(self, v, q) -> bool:
        return Meta("ok", _flat_nums(q)[0], _flat_nums(q)[1]).verify(v)

    def a2(self, facts: list) -> dict:
        status = []
        for name, v in facts:
            if name in self.named:
                status.append("verified" if self.match_one(v, self.named[name]) else "contradicted")
            else:
                status.append("verified" if self.verify(v) else "unmatched")
        return {"status": status, "a2": bool(status) and "contradicted" not in status and "verified" in status,
                "a2_strict": bool(status) and all(x == "verified" for x in status)}


def _flat_nums(x):
    nums, dates = [], set()
    _flatten(x, nums, dates, budget=[0])
    return nums, dates


@functools.lru_cache(maxsize=None)
def _loop_names(fn) -> frozenset:
    """Names bound inside loops (targets and bodies) in the template source: their final values are leftovers."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While, ast.comprehension)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    out.add(sub.id)
    return frozenset(out)



def meta_for(r: dict) -> Meta:
    seed = (r.get("meta") or {}).get("seed")
    if seed is None:
        return Meta("none")
    lib, fns = _gens()
    if family(r) not in fns:
        return Meta("none")
    try:
        with _LOCK:
            L, ok = lib.regen(fns, r)
    except Exception:
        return Meta("regen_error")
    if not ok:
        return Meta("regen_mismatch")
    nums, dates = [], set()
    _flatten({k: v for k, v in L.items() if k not in ("rng",) and not callable(v)}, nums, dates, budget=[0])
    try:
        for alt in lib.gold_facts(family(r), L, r):
            for kind, payload in alt:
                if kind in ("nums", "seq", "scaled"):
                    _flatten(list(payload), nums, dates, budget=[0])
    except Exception:  # template without probe gold facts (KeyError) or odd locals: locals alone
        pass
    loops = _loop_names(fns[family(r)])
    named = {k: v for k, v in L.items() if len(k) >= 3 and k not in loops and not k.startswith("_")
             and ((isinstance(v, (int, float)) and not isinstance(v, bool)) or isinstance(v, dt.date))}
    return Meta("ok", nums, dates, named)
