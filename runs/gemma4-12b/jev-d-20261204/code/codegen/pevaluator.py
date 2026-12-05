"""Format-P program evaluator and guards G2-G5 (PLAN_CODE rev 3, section 1).

The program is 1-6 lines `name = expr` in a restricted Python. It is NOT exec'd: a small AST interpreter walks a whitelisted
tree, with a wall-clock deadline (50 ms default) checked at every node (thread-safe, unlike SIGALRM in probe_lib) and hard caps
on the few single operations that could run long in C (pow, list length). Non-integer numbers are Decimal (money-safe).

Guards (all must pass, else the serving path falls back to the stage-1 answer):
  G2 execution without error (this interpreter)
  G3 grounding: every numeric literal occurs in the NORMALISED item text as n, n/100 or 1+-n/100 (expr v3 rule, eval_expr2.py),
     or is a unit constant; strings are only HH:MM inside minutes() and must occur (normalised) in the text.
     Normalisation: NFKC (full-width digits/punctuation -> ASCII), kanji numerals (一..九, 十/百/千/万/億, mixed "3千", "2.5万"; only next to a digit or followed by a unit/counter)
     converted, thousands separators removed ("1,234,567" -> 1234567), month names -> 1-12, HH:MM split into H and MM,
     numbers that occur ONLY inside identifier tokens (R53, cache-6, v4.16.9, INV-2024-001, #442, §2.1, 第3条) are removed.
     Differences from expr v3: no co-location rule (not in the plan); integers inside date(...) are not exempt (month names and
     unit constants cover them).
  G4 type/range sanity: every fact is an int/Decimal (finite, |x| < 1e12), a date (1900-2200), an HH:MM string, or a list of
     <= 50 such numbers.
  G5 no boolean facts (also inside lists) and no fact whose NAME or VALUE equals an option label / option description / option
     code (numeric labels compared numerically, e.g. "$12.34" == 12.34; for score questions the codes 0..k-1 are option ids).
"""
from __future__ import annotations

import ast
import datetime as dt
import decimal
import math
import re
import time
import unicodedata
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP

UNIT_CONSTANTS = {0, 0.5, 1, 2, 7, 12, 24, 30, 31, 52, 60, 100, 365, 1000, 1440, 3600}
MAX_LINES = 6
MAX_LIST = 1000
ABS_MAX = Decimal("1e12")


class PError(Exception):
    """Any rejection inside the evaluator (validation or runtime)."""


class PTimeout(PError):
    pass


# --------------------------------------------------------------------------- helpers exposed to programs
def _is_num(x):
    return isinstance(x, (int, Decimal)) and not isinstance(x, bool)


def _num(x, what="number"):
    if not _is_num(x):
        raise PError(f"{what} expected, got {type(x).__name__}")
    return x


def _int(x, what="integer"):
    _num(x, what)
    if isinstance(x, Decimal):
        if x != x.to_integral_value():
            raise PError(f"{what} expected, got {x}")
        return int(x)
    return x


def _date(x):
    if not isinstance(x, dt.date):
        raise PError(f"date expected, got {type(x).__name__}")
    return x


def _seq(x):
    if not isinstance(x, list):
        raise PError(f"list expected, got {type(x).__name__}")
    return x


def h_round(x, n=None):
    x = Decimal(_num(x))
    if n is None:
        return int(x.quantize(Decimal(1), rounding=ROUND_HALF_UP))
    n = _int(n, "round digits")
    if not -6 <= n <= 12:
        raise PError("round digits out of range")
    return x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)  # half-up (money), not Python's banker's rounding


def h_abs(x):
    return abs(_num(x))


def _minmax(fn, args):
    if len(args) == 1:
        vals = _seq(args[0])
    else:
        vals = list(args)
    if not vals:
        raise PError("empty sequence")
    kinds = {("date" if isinstance(v, dt.date) else "num" if _is_num(v) else "bad") for v in vals}
    if "bad" in kinds or len(kinds) > 1:
        raise PError("min/max needs all numbers or all dates")
    return fn(vals)


def h_min(*a):
    return _minmax(min, a)


def h_max(*a):
    return _minmax(max, a)


def h_sum(xs):
    return sum((_num(v) for v in _seq(xs)), 0)


def h_len(xs):
    return len(_seq(xs))


def h_sorted(xs):
    xs = _seq(xs)
    _minmax(min, [xs]) if xs else None
    return sorted(xs)


def h_days_between(d1, d2):
    return (_date(d2) - _date(d1)).days


def h_add_days(d, n):
    n = _int(n, "days")
    if abs(n) > 100_000:
        raise PError("add_days out of range")
    return _date(d) + dt.timedelta(days=n)


def h_date(y, m, d):
    try:
        return dt.date(_int(y), _int(m), _int(d))
    except ValueError as e:
        raise PError(f"bad date: {e}")


def h_pct(a, b):
    b = Decimal(_num(b))
    if b == 0:
        raise PError("pct of zero")
    return Decimal(_num(a)) / b * 100


_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")


def h_minutes(s):
    if not isinstance(s, str):
        raise PError("minutes() needs a \"HH:MM\" string")
    m = _HHMM.match(s.strip())
    if not m or int(m.group(1)) > 24 or int(m.group(2)) > 59:
        raise PError(f"bad time {s!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def h_hhmm(m):
    """Time of day (wraps at 24 h): 615 -> "10:15", 1500 -> "01:00"."""
    m = _int(h_round(m), "minutes")
    m %= 1440
    return f"{m // 60:02d}:{m % 60:02d}"


HELPERS = {"round": h_round, "abs": h_abs, "min": h_min, "max": h_max, "sum": h_sum, "len": h_len, "sorted": h_sorted,
           "days_between": h_days_between, "add_days": h_add_days, "date": h_date, "pct": h_pct, "minutes": h_minutes,
           "hhmm": h_hhmm}
ARITY = {"round": (1, 2), "abs": (1, 1), "min": (1, 50), "max": (1, 50), "sum": (1, 1), "len": (1, 1), "sorted": (1, 1),
         "days_between": (2, 2), "add_days": (2, 2), "date": (3, 3), "pct": (2, 2), "minutes": (1, 1), "hhmm": (1, 1)}

# --------------------------------------------------------------------------- validation
_ALLOWED = (ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
            ast.IfExp, ast.Call, ast.List,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
            ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,30}$")
RESERVED = set(HELPERS) | {"True", "False", "None"}


def validate(tree: ast.Module, max_lines: int = MAX_LINES) -> None:
    if not isinstance(tree, ast.Module) or not 1 <= len(tree.body) <= max_lines:
        raise PError(f"need 1..{max_lines} assignments")
    defined: set[str] = set()
    for st in tree.body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            raise PError("only `name = expr` lines are allowed")
        for node in ast.walk(st.value):
            if not isinstance(node, _ALLOWED):
                raise PError(f"disallowed syntax {type(node).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in HELPERS or node.keywords:
                    raise PError("disallowed call")
                lo, hi = ARITY[node.func.id]
                if not lo <= len(node.args) <= hi or any(isinstance(a, ast.Starred) for a in node.args):
                    raise PError(f"bad arity for {node.func.id}")
                if node.func.id == "minutes" and not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    raise PError("minutes() takes a string literal")
            if isinstance(node, ast.Constant):
                v = node.value
                if isinstance(v, bool) or v is None or not isinstance(v, (int, float, str)):
                    raise PError(f"disallowed constant {v!r}")
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                is_func = any(isinstance(p, ast.Call) and p.func is node for p in ast.walk(st.value))
                if not is_func and node.id not in defined:
                    raise PError(f"undefined name {node.id}")
        # strings only directly inside minutes()
        str_ok = {id(c.args[0]) for c in ast.walk(st.value) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "minutes"}
        for node in ast.walk(st.value):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in str_ok:
                raise PError("string literal outside minutes()")
        name = st.targets[0].id
        if not NAME_RE.match(name) or name in RESERVED:
            raise PError(f"bad name {name}")
        defined.add(name)


# --------------------------------------------------------------------------- interpreter
class _Run:
    def __init__(self, timeout: float):
        self.deadline = time.perf_counter() + timeout
        self.env: dict[str, object] = {}

    def tick(self):
        if time.perf_counter() > self.deadline:
            raise PTimeout("timeout")

    def ev(self, n):  # noqa: C901
        self.tick()
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, float):
                return Decimal(repr(v)) if "e" not in repr(v) else Decimal(v)
            return v
        if isinstance(n, ast.Name):
            return self.env[n.id]
        if isinstance(n, ast.List):
            out = [self.ev(e) for e in n.elts]
            if len(out) > MAX_LIST:
                raise PError("list too long")
            return out
        if isinstance(n, ast.UnaryOp):
            v = self.ev(n.operand)
            if isinstance(n.op, ast.Not):
                return not _truth(v)
            v = _num(v)
            return -v if isinstance(n.op, ast.USub) else +v
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                for e in n.values:
                    v = self.ev(e)
                    if not _truth(v):
                        return v
                return v
            for e in n.values:
                v = self.ev(e)
                if _truth(v):
                    return v
            return v
        if isinstance(n, ast.IfExp):
            return self.ev(n.body) if _truth(self.ev(n.test)) else self.ev(n.orelse)
        if isinstance(n, ast.Compare):
            left = self.ev(n.left)
            for op, rc in zip(n.ops, n.comparators):
                right = self.ev(rc)
                if not _compare(left, op, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.BinOp):
            return _binop(self.ev(n.left), n.op, self.ev(n.right))
        if isinstance(n, ast.Call):
            args = [self.ev(a) for a in n.args]
            return HELPERS[n.func.id](*args)
        raise PError(f"unsupported {type(n).__name__}")


def _truth(v):
    if isinstance(v, bool):
        return v
    if _is_num(v):
        return v != 0
    raise PError(f"truth value of {type(v).__name__}")


def _compare(a, op, b):
    ok_pair = (_is_num(a) and _is_num(b)) or (isinstance(a, dt.date) and isinstance(b, dt.date)) or \
              (isinstance(a, str) and isinstance(b, str)) or (isinstance(a, bool) and isinstance(b, bool))
    if not ok_pair:
        raise PError(f"cannot compare {type(a).__name__} and {type(b).__name__}")
    if isinstance(op, ast.Lt): return a < b
    if isinstance(op, ast.LtE): return a <= b
    if isinstance(op, ast.Gt): return a > b
    if isinstance(op, ast.GtE): return a >= b
    if isinstance(op, ast.Eq): return a == b
    if isinstance(op, ast.NotEq): return a != b
    raise PError("bad comparison")


def _binop(a, op, b):  # noqa: C901
    if isinstance(op, ast.Add) and isinstance(a, list) and isinstance(b, list):
        if len(a) + len(b) > MAX_LIST:
            raise PError("list too long")
        return a + b
    a, b = _num(a), _num(b)
    if isinstance(op, ast.Add): r = a + b
    elif isinstance(op, ast.Sub): r = a - b
    elif isinstance(op, ast.Mult): r = a * b
    elif isinstance(op, ast.Div):
        if b == 0: raise PError("division by zero")
        r = Decimal(a) / Decimal(b)
    elif isinstance(op, (ast.FloorDiv, ast.Mod)):
        if b == 0: raise PError("division by zero")
        if isinstance(a, int) and isinstance(b, int):
            r = a // b if isinstance(op, ast.FloorDiv) else a % b
        else:
            q = (Decimal(a) / Decimal(b)).to_integral_value(rounding=ROUND_FLOOR)  # Python floor semantics, not Decimal's truncation
            r = q if isinstance(op, ast.FloorDiv) else Decimal(a) - Decimal(b) * q
    elif isinstance(op, ast.Pow):
        if abs(b) > 64 or abs(a) > ABS_MAX:
            raise PError("power out of range")
        if isinstance(b, Decimal) and b == b.to_integral_value():
            b = int(b)
        if isinstance(a, int) and isinstance(b, int) and b >= 0:
            r = a ** b
        else:
            if a == 0 and b < 0: raise PError("division by zero")
            if a < 0 and not isinstance(b, int): raise PError("complex power")
            r = Decimal(a) ** Decimal(b)
    else:
        raise PError("bad operator")
    if abs(r) > Decimal("1e30"):
        raise PError("overflow")
    return r


def run_program(code: str, timeout: float = 0.05, max_lines: int = MAX_LINES) -> dict:
    """Parse, validate and run. Returns {ok, stage, err, env (ordered name -> value)}. Never raises."""
    t0 = time.perf_counter()
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"ok": False, "stage": "syntax", "err": f"SyntaxError: {e.msg}", "env": {}}
    try:
        validate(tree, max_lines)
    except PError as e:
        return {"ok": False, "stage": "validate", "err": str(e)[:160], "env": {}}
    run = _Run(timeout)
    try:
        with decimal.localcontext() as ctx:
            ctx.prec = 28
            ctx.traps[decimal.InvalidOperation] = True
            for st in tree.body:
                run.env[st.targets[0].id] = run.ev(st.value)
        res = {"ok": True, "stage": "ok", "err": None}
    except PTimeout:
        res = {"ok": False, "stage": "timeout", "err": "timeout"}
    except (PError, ArithmeticError, ValueError, TypeError, OverflowError, KeyError, RecursionError) as e:
        res = {"ok": False, "stage": "runtime", "err": f"{type(e).__name__}: {str(e)[:120]}"}
    res["env"] = dict(run.env)
    res["ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return res


# --------------------------------------------------------------------------- value rendering
def render_value(v) -> str:
    """Canonical text of a fact value as it is appended to the state: no thousands separators, <= 6 decimals."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, Decimal):
        q = v.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP) if abs(v) < Decimal("1e15") else v
        if q == q.to_integral_value():
            return str(int(q))
        s = format(q.normalize(), "f")
        return s
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(render_value(x) for x in v) + "]"
    return str(v)


def json_value(v):
    if isinstance(v, bool) or isinstance(v, int) or v is None:
        return v
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, list):
        return [json_value(x) for x in v]
    return str(v)


# --------------------------------------------------------------------------- text normalisation / literal pool (G3)
_KDIG = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "壱": 1, "弐": 2, "参": 3}
_KSMALL = {"十": 10, "百": 100, "千": 1000}
_KLARGE = {"万": 10_000, "億": 100_000_000}
_KUNIT = re.compile(r"(円|人|件|日|時|分|秒|年|月|週|か月|ヶ月|個|台|回|名|歳|倍|割|%|％|km|kg|ドル|時間|営業日|社|本|枚|点|位|番|階|万|億|ポイント|GB|MB)")
_KRUN = re.compile(r"[0-9.〇零一二三四五六七八九壱弐参十百千万億]+")
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                           "october", "november", "december"])}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
_MONTH_RE = re.compile(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\.?", re.I)
# identifier tokens: start with a letter / # / § and contain a digit (R53, cache-6, v4.16.9, INV-2024-001, Q4_0, #442, §2.1); 第3条/第2.1項
_ID_RE = re.compile(r"(?<![0-9])(?:[A-Za-z§#][A-Za-z0-9_\-#§]*[0-9][A-Za-z0-9_\-.]*|第[0-9.]+[条項章節号])")
_THOUS_RE = re.compile(r"(?<![0-9.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![0-9])")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_TIME_RE = re.compile(r"(?<![0-9])(\d{1,2}):(\d{2})(?![0-9])")
_JTIME_RE = re.compile(r"(午前|午後)?(\d{1,2})時(?:(\d{1,2})分|半)?")


def kanji_to_number(s: str):
    """Kanji numerals, possibly mixed with Arabic digits: 二十五 -> 25, 三千五百 -> 3500, 2.5万 -> 25000, 1万2000 -> 12000,
    二〇二五 -> 2025. Returns Decimal or None."""
    toks = re.findall(r"\d+(?:\.\d+)?|[〇零一二三四五六七八九壱弐参]+|[十百千万億]", s)
    if not toks:
        return None
    total = Decimal(0); section = Decimal(0); cur = None
    for t in toks:
        if t in _KSMALL:
            section += (cur if cur is not None else 1) * _KSMALL[t]; cur = None
        elif t in _KLARGE:
            section += cur if cur is not None else 0
            total += (section if section else 1) * _KLARGE[t]; section = Decimal(0); cur = None
        else:
            if t[0].isdigit():
                v = Decimal(t)
            else:
                v = Decimal(int("".join(str(_KDIG[c]) for c in t)))
            cur = v
    return total + section + (cur if cur is not None else 0)


def normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _q(x) -> Decimal:
    return Decimal(x).quantize(Decimal("0.000000001"), rounding=ROUND_HALF_UP)


def literal_pool(text: str) -> tuple[set, set]:
    """(numbers, HH:MM strings) that a program may use as literals. Numbers are Decimals rounded to 1e-9."""
    t = normalise(text)
    nums: set = set()
    times: set = set()
    for m in _TIME_RE.finditer(t):
        h, mi = int(m.group(1)), int(m.group(2))
        if h <= 24 and mi <= 59:
            times.add(f"{h:02d}:{mi:02d}")
    for m in _JTIME_RE.finditer(t):
        h = int(m.group(2)) + (12 if m.group(1) == "午後" and int(m.group(2)) < 12 else 0)
        mi = 30 if m.group(0).endswith("半") else int(m.group(3) or 0)
        if h <= 24 and mi <= 59:
            times.add(f"{h:02d}:{mi:02d}")
            nums.add(_q(h))
    for m in _MONTH_RE.finditer(t):
        nums.add(_q(MONTHS[m.group(1).lower()]))
    t = _ID_RE.sub(" ", t)                     # numbers only inside identifier tokens are dropped
    for m in _KRUN.finditer(t):
        run = m.group(0)
        # count only kanji numerals adjacent to an Arabic digit or followed by a counter/unit (万が一, a bare 億: not counted)
        if re.search(r"[〇零一二三四五六七八九壱弐参十百千万億]", run) and (
                re.search(r"\d", run) or re.match(_KUNIT, t[m.end():m.end() + 2])):
            try:
                v = kanji_to_number(run)
                if v is not None:
                    nums.add(_q(v))
            except (decimal.InvalidOperation, KeyError):
                pass
    for m in _THOUS_RE.finditer(t):
        nums.add(_q(m.group(0).replace(",", "")))
    t = _THOUS_RE.sub(" ", t)
    for m in _NUM_RE.finditer(t):              # HH:MM is split here into H and MM by construction
        nums.add(_q(m.group(0)))
    return nums, times


_UNIT_Q = {_q(str(u)) for u in UNIT_CONSTANTS}


def literal_grounded(v, pool: set) -> bool:
    v = abs(Decimal(v))
    if _q(v) in _UNIT_Q:
        return True
    cands = {_q(v), _q(v * 100), _q((v - 1) * 100), _q((1 - v) * 100)}  # n, n/100, 1+n/100, 1-n/100
    return bool(cands & pool)


def program_literals(code: str):
    """(numeric literal Decimals, string literals) of a program."""
    tree = ast.parse(code)
    nums, strs = [], []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and not isinstance(n.value, bool):
            if isinstance(n.value, (int, float)):
                nums.append(Decimal(repr(n.value)) if isinstance(n.value, float) else Decimal(n.value))
            elif isinstance(n.value, str):
                strs.append(n.value)
    return nums, strs


def g3_grounding(code: str, text: str, pool=None) -> list[str]:
    """Ungrounded literals ([] = pass)."""
    nums_pool, times = pool if pool is not None else literal_pool(text)
    lits, strs = program_literals(code)
    bad = [render_value(v) for v in lits if not literal_grounded(v, nums_pool)]
    for s in strs:
        m = _HHMM.match(s.strip())
        if not m or f"{int(m.group(1)):02d}:{m.group(2)}" not in times:
            bad.append(repr(s))
    return bad


# --------------------------------------------------------------------------- G4 / G5
def _num_ok(x) -> bool:
    if isinstance(x, bool) or not _is_num(x):
        return False
    if isinstance(x, Decimal) and not x.is_finite():
        return False
    return abs(x) < ABS_MAX


def g4_sanity(value) -> str | None:
    if isinstance(value, bool):
        return None  # booleans are G5's business
    if _is_num(value):
        return None if _num_ok(value) else "number not finite or |x| >= 1e12"
    if isinstance(value, dt.date):
        return None if 1900 <= value.year <= 2200 else "date out of range"
    if isinstance(value, str):
        return None if _HHMM.match(value) else "string fact"
    if isinstance(value, list):
        if not value or len(value) > 50:
            return "list empty or > 50"
        if all(isinstance(x, bool) for x in value):
            return None  # G5
        return None if all(_num_ok(x) or isinstance(x, bool) for x in value) else "list of non-numbers"
    return f"type {type(value).__name__}"


def _norm_label(s: str) -> str:
    return re.sub(r"[^0-9a-z぀-ヿ一-鿿]+", "", normalise(str(s)).lower())


def _label_number(s: str):
    t = normalise(str(s)).strip()
    t = re.sub(r"^(?:US\$|\$|¥|￥|€|£|JPY|USD)\s*", "", t, flags=re.I)
    t = re.sub(r"\s*(?:円|ドル|%|件|個|日|時間|分|h|days?|hours?|min)$", "", t, flags=re.I)
    t = t.replace(",", "")
    try:
        return Decimal(t) if re.fullmatch(r"-?\d+(?:\.\d+)?", t) else None
    except decimal.InvalidOperation:
        return None


_DATE_PATS = [
    (re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"), "ymd"),
    (re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"), "ymd"),
    (re.compile(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", re.I), "mdy"),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?,?\s+(\d{4})", re.I), "dmy"),
]


def label_dates(s: str) -> set:
    """Dates written in an option label (2025年9月3日, 2025-09-03, 2025/9/3, Sep 3, 2025, 3 September 2025)."""
    t = normalise(str(s)); out = set()
    for rx, kind in _DATE_PATS:
        for m in rx.finditer(t):
            try:
                if kind == "ymd":
                    out.add(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
                elif kind == "mdy":
                    out.add(dt.date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))))
                else:
                    out.add(dt.date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))))
            except (ValueError, KeyError):
                pass
    return out


def option_ids(question: dict, codes: list[str] | None = None) -> tuple[set, set, set]:
    """(normalised label strings, numeric label values, date/time strings) that a fact must not equal."""
    qtype = question.get("type", "choice")
    labels: list[str] = []
    if qtype == "noul":
        labels = ["yes", "no", "true", "false"]
    elif qtype == "score":
        labels = [str(i) for i in range(len(question["criteria"]))] + [str(c) for c in question["criteria"]]
    else:
        crit = question["criteria"]
        labels = [str(k) for k in crit] + [str(v) for v in crit.values() if v is not None]
    strs = {_norm_label(x) for x in labels if _norm_label(x)}
    nums = {n for n in (_label_number(x) for x in labels) if n is not None}   # labels that ARE numbers ("4", "$12.34", "15%")
    raw = {normalise(str(x)).strip() for x in labels}
    raw |= {d.isoformat() for x in labels for d in label_dates(x)}  # a date fact equal to a date written in an option
    for c in codes or []:  # option codes: compared case-sensitively (names are lowercase, so letter codes A..Z never collide)
        raw.add(str(c))
        n = _label_number(c)
        if n is not None:
            nums.add(n)
    return strs, nums, raw


def _contains_bool(v) -> bool:
    return isinstance(v, bool) or (isinstance(v, list) and any(isinstance(x, bool) for x in v))


def g5_leak(name: str, value, opt) -> str | None:
    strs, nums, raw = opt
    if _contains_bool(value):
        return "boolean fact"
    if _norm_label(name) in strs or name in raw:
        return "fact name equals an option"
    vals = value if isinstance(value, list) else [value]
    for x in vals:
        if _is_num(x) and any(abs(Decimal(x) - n) <= Decimal("1e-9") * max(Decimal(1), abs(n)) for n in nums):
            return "fact value equals an option"
        if isinstance(x, (str, dt.date)):
            s = x.isoformat() if isinstance(x, dt.date) else x
            if s in raw or _norm_label(s) in strs:
                return "fact value equals an option"
    return None


def _is_const(n) -> bool:
    return isinstance(n, ast.Constant) or (isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd))
                                           and isinstance(n.operand, ast.Constant))


def decision_ops(code: str, fact: str) -> str | None:
    """G5 data-flow check: trace the fact back through the assignments it depends on (each loaded name -> its latest
    assignment before the use). Reject if the chain contains a Compare, a BoolOp, `not`, or an IfExp whose branches are both
    constants (a decision encoded as a number). min/max stay allowed."""
    body = ast.parse(code).body
    last = {}
    defs = []  # (index, name, expr, {loaded name: defining index})
    for i, st in enumerate(body):
        dep = {n.id: last[n.id] for n in ast.walk(st.value) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in last}
        defs.append((st.targets[0].id, st.value, dep))
        last[st.targets[0].id] = i
    if fact not in last:
        return None
    todo, seen = [last[fact]], set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        name, expr, dep = defs[i]
        for n in ast.walk(expr):
            if isinstance(n, ast.Compare):
                return f"depends on a comparison ({name})"
            if isinstance(n, ast.BoolOp):
                return f"depends on and/or ({name})"
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
                return f"depends on not ({name})"
            if isinstance(n, ast.IfExp) and _is_const(n.body) and _is_const(n.orelse):
                return f"constant-branch if-else ({name})"
        todo.extend(dep.values())
    return None


def check_program(code: str, facts: list[str], text: str, question: dict, codes: list[str] | None = None,
                  timeout: float = 0.05, pool=None) -> dict:
    """Run G2-G5 on a parsed program. Returns {g2, g3, g4, g5, pass, err, ungrounded, facts: [(name, value)], reasons}."""
    out = {"g2": False, "g3": False, "g4": False, "g5": False, "pass": False, "err": None, "ungrounded": [], "facts": [],
           "reasons": []}
    r = run_program(code, timeout)
    out["exec_ms"] = r.get("ms")
    if not r["ok"]:
        out["err"] = f"{r['stage']}: {r['err']}"
        return out
    out["g2"] = True
    missing = [f for f in facts if f not in r["env"]]
    if missing or not facts:
        out["g2"] = False
        out["err"] = f"facts not defined: {missing}" if missing else "no facts"
        return out
    fv = [(f, r["env"][f]) for f in facts]
    out["facts"] = fv
    try:
        out["ungrounded"] = g3_grounding(code, text, pool)
    except (SyntaxError, decimal.InvalidOperation) as e:
        out["ungrounded"] = [f"error {e}"]
    out["g3"] = not out["ungrounded"]
    g4 = [(f, g4_sanity(v)) for f, v in fv]
    out["g4"] = all(e is None for _, e in g4)
    out["reasons"] += [f"G4 {f}: {e}" for f, e in g4 if e]
    opt = option_ids(question, codes)
    g5 = [(f, g5_leak(f, v, opt) or decision_ops(code, f)) for f, v in fv]
    out["g5"] = all(e is None for _, e in g5)
    out["reasons"] += [f"G5 {f}: {e}" for f, e in g5 if e]
    if not out["g3"]:
        out["reasons"].append(f"G3 ungrounded {out['ungrounded']}")
    out["pass"] = out["g2"] and out["g3"] and out["g4"] and out["g5"]
    return out
