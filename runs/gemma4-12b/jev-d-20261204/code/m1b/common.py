"""Shared helpers for M1b: normalisation, number parsing/formatting, IO."""
import hashlib, json, math, re, unicodedata
from fractions import Fraction

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


def norm(t, mask_numbers=False):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    if mask_numbers:
        t = re.sub(r"\d+(?:[.,]\d+)*", "<n>", t)
    t = re.sub(r"[^\w<>]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def words(t):
    return norm(t).split()


def shingles(t, n=13):
    w = words(t)
    if len(w) < n:
        return {sha(" ".join(w))} if w else set()
    return {sha(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def parse_num(s):
    """Single number in a string (allows $, %, commas, a/b fraction, units). None if 0 or >1 numbers."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s) if math.isfinite(s) else None
    s = str(s).strip().replace("$", "").replace("−", "-")
    m = re.fullmatch(r"\s*(-?\d+)\s*/\s*(\d+)\s*", s)
    if m and int(m.group(2)):
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    nums = NUM_RE.findall(s)
    if len(nums) != 1:
        return None
    rest = NUM_RE.sub("", s, count=1).strip().lower()
    if re.search(r"[a-z]{3,}", rest) and rest not in ("percent",) and not re.fullmatch(r"[a-z .]*", rest):
        return None
    try:
        return float(nums[0].replace(",", ""))
    except ValueError:
        return None


def decimals_of(s):
    m = re.search(r"\.(\d+)", str(s))
    return len(m.group(1)) if m else 0


def fmt(v, dec):
    if dec <= 0:
        return str(int(round(v)))
    return f"{v:.{dec}f}"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
