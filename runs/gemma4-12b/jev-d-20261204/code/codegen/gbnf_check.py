"""Tiny offline GBNF matcher (subset used by grammar_p.gbnf: literals, [classes], refs, groups, |, ? * + {m} {m,} {m,n}).
Full-string acceptance by memoised set-of-end-positions matching (no left recursion in our grammar). For tests and for
re-checking samples offline (G1); llama-server enforces the same grammar at sampling time.
usage: python gbnf_check.py grammar.gbnf < text   (exit 0 = accepted)
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache

_ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "]": "]", "[": "[", "-": "-", "^": "^"}


class Grammar:
    def __init__(self, src: str):
        self.rules: dict[str, tuple] = {}
        body: dict[str, str] = {}
        cur = None
        for line in src.splitlines():
            s = _strip_comment(line)
            m = re.match(r"^\s*([A-Za-z][A-Za-z0-9_-]*)\s*::=(.*)$", s)
            if m:
                cur = m.group(1); body[cur] = m.group(2)
            elif cur and s.strip():
                body[cur] += " " + s
        for k, v in body.items():
            self.s, self.i = v, 0
            node = self._alt()
            self._ws()
            if self.i != len(self.s):
                raise ValueError(f"rule {k}: trailing {self.s[self.i:]!r}")
            self.rules[k] = node

    # ---------------- parser
    def _ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\n":
            self.i += 1

    def _alt(self):
        seqs = [self._seq()]
        while True:
            self._ws()
            if self.i < len(self.s) and self.s[self.i] == "|":
                self.i += 1; seqs.append(self._seq())
            else:
                return ("alt", seqs)

    def _seq(self):
        items = []
        while True:
            self._ws()
            if self.i >= len(self.s) or self.s[self.i] in "|)":
                return ("seq", items)
            items.append(self._postfix(self._atom()))

    def _atom(self):
        c = self.s[self.i]
        if c == '"':
            self.i += 1; out = []
            while self.s[self.i] != '"':
                ch = self.s[self.i]
                if ch == "\\":
                    self.i += 1; ch = _ESC[self.s[self.i]]
                out.append(ch); self.i += 1
            self.i += 1
            return ("lit", "".join(out))
        if c == "[":
            self.i += 1; neg = False
            if self.s[self.i] == "^":
                neg = True; self.i += 1
            ranges = []
            while self.s[self.i] != "]":
                a = self._cls_char()
                if self.s[self.i] == "-" and self.s[self.i + 1] != "]":
                    self.i += 1; b = self._cls_char()
                else:
                    b = a
                ranges.append((a, b))
            self.i += 1
            return ("cls", neg, tuple(ranges))
        if c == "(":
            self.i += 1; node = self._alt(); self._ws()
            assert self.s[self.i] == ")"; self.i += 1
            return node
        m = re.match(r"[A-Za-z][A-Za-z0-9_-]*", self.s[self.i:])
        if not m:
            raise ValueError(f"bad token at {self.s[self.i:]!r}")
        self.i += m.end()
        return ("ref", m.group(0))

    def _cls_char(self):
        ch = self.s[self.i]
        if ch == "\\":
            self.i += 1; ch = _ESC[self.s[self.i]]
        self.i += 1
        return ch

    def _postfix(self, node):
        if self.i < len(self.s):
            c = self.s[self.i]
            if c == "?":
                self.i += 1; return ("rep", node, 0, 1)
            if c == "*":
                self.i += 1; return ("rep", node, 0, None)
            if c == "+":
                self.i += 1; return ("rep", node, 1, None)
            if c == "{":
                m = re.match(r"\{(\d+)(,(\d*))?\}", self.s[self.i:])
                self.i += m.end()
                lo = int(m.group(1)); hi = lo if m.group(2) is None else (int(m.group(3)) if m.group(3) else None)
                return ("rep", node, lo, hi)
        return node

    # ---------------- matcher
    def accepts(self, text: str, start: str = "root") -> bool:
        memo: dict = {}

        def m(node, pos) -> frozenset:
            k = node[0]
            if k == "lit":
                return frozenset([pos + len(node[1])]) if text.startswith(node[1], pos) else frozenset()
            if k == "cls":
                if pos >= len(text):
                    return frozenset()
                ch = text[pos]; hit = any(a <= ch <= b for a, b in node[2])
                return frozenset([pos + 1]) if hit != node[1] else frozenset()
            if k == "ref":
                key = (node[1], pos)
                if key not in memo:
                    memo[key] = frozenset()  # guards accidental left recursion
                    memo[key] = m(self.rules[node[1]], pos)
                return memo[key]
            if k == "seq":
                cur = {pos}
                for it in node[1]:
                    nxt = set()
                    for p in cur:
                        nxt |= m(it, p)
                    cur = nxt
                    if not cur:
                        break
                return frozenset(cur)
            if k == "alt":
                out = set()
                for sq in node[1]:
                    out |= m(sq, pos)
                return frozenset(out)
            if k == "rep":
                _, sub, lo, hi = node
                out = set(); frontier = {pos}; seen = set(); n = 0
                if lo == 0:
                    out.add(pos)
                while frontier and (hi is None or n < hi):
                    n += 1; nxt = set()
                    for p in frontier:
                        nxt |= m(sub, p)
                    if hi is None:
                        nxt -= seen; seen |= nxt
                    if n >= lo:
                        out |= nxt
                    frontier = nxt
                return frozenset(out)
            raise ValueError(k)

        return len(text) in m(self.rules[start], 0)


def _strip_comment(line: str) -> str:
    out, q = [], False
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and q:
            out.append(line[i:i + 2]); i += 2; continue
        if c == '"':
            q = not q
        if c == "#" and not q and not _in_class(line, i):
            break
        out.append(c); i += 1
    return "".join(out)


def _in_class(line, i):
    depth = 0
    for j in range(i):
        if line[j] == "[": depth = 1
        elif line[j] == "]": depth = 0
    return depth == 1


@lru_cache(maxsize=4)
def load(path: str) -> Grammar:
    return Grammar(open(path, encoding="utf-8").read())


if __name__ == "__main__":
    g = load(sys.argv[1])
    sys.exit(0 if g.accepts(sys.stdin.read()) else 1)
