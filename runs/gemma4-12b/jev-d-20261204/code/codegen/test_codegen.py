"""Unit tests: evaluator, guards G2-G5 (incl. adversarial), format parsing, GBNF grammar accept/reject.
run: python3 -m unittest test_codegen -v   (from train/codegen)"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time
import unittest
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pevaluator as E  # noqa: E402
import pformat as F  # noqa: E402
from gbnf_check import load  # noqa: E402

G = load(F.GRAMMAR_PATH)
CHOICE = {"type": "choice", "instructions": "Which plan?", "criteria": {"basic": "$12.34", "pro": "Pro", "R53": "Rule R53"}}
NUMCHOICE = {"type": "choice", "instructions": "How many?", "criteria": {"3": "3", "4": "4", "5": "5"}}
NOUL = {"type": "noul", "instructions": "Is it within budget?", "criteria": None}
SCORE = {"type": "score", "instructions": "Rate", "criteria": ["bad", "ok", "good"]}


class Evaluator(unittest.TestCase):
    def run_ok(self, code):
        r = E.run_program(code)
        self.assertTrue(r["ok"], r)
        return r["env"]

    def test_arith_decimal(self):
        env = self.run_ok("a = 0.1 + 0.2\nb = 10 / 4\nc = 7 // 2\nd = -7 // 2\ne = 7.5 % 2\nf = 2 ** 10")
        self.assertEqual(env["a"], Decimal("0.3"))
        self.assertEqual(env["b"], Decimal("2.5"))
        self.assertEqual((env["c"], env["d"]), (3, -4))
        self.assertEqual(env["e"], Decimal("1.5"))
        self.assertEqual(env["f"], 1024)

    def test_money_round_half_up(self):
        env = self.run_ok("t = round(2.675, 2)\nu = round(2.5)\nv = round(1234 * 1.1)")
        self.assertEqual(env["t"], Decimal("2.68"))
        self.assertEqual(env["u"], 3)
        self.assertEqual(env["v"], 1357)

    def test_helpers(self):
        env = self.run_ok('d1 = date(2026, 3, 1)\nd2 = add_days(d1, 30)\nn = days_between(d1, d2)\np = pct(3, 8)\n'
                          'm = minutes("09:45") + 90\nt = hhmm(m)')
        self.assertEqual(env["d2"], dt.date(2026, 3, 31))
        self.assertEqual(env["n"], 30)
        self.assertEqual(env["p"], Decimal("37.5"))
        self.assertEqual(env["t"], "11:15")
        env = self.run_ok("a = max([3, 9, 4])\nb = min(3, 9)\nc = sum([1, 2.5])\nd = len([1, 2])\ne = sorted([3, 1, 2])\n"
                          "f = abs(-4) if a > 5 and not b > 5 else 0")
        self.assertEqual((env["a"], env["b"], env["c"], env["d"], env["e"], env["f"]), (9, 3, Decimal("3.5"), 2, [1, 2, 3], 4))
        self.assertEqual(self.run_ok('x = hhmm(1500)')["x"], "01:00")

    def test_rejections(self):
        bad = ["import os", "x = __import__('os')", "x = (1).real", "x = open('f')", "x = [i for i in [1]]", "x = lambda: 1",
               "x = y + 1", "x = 'abc'", "x = minutes(y)", "x = round(1, ndigits=2)", "def f(): pass", "x = eval('1')",
               "x = 1\nx2 = 2\nx3 = 3\nx4 = 4\nx5 = 5\nx6 = 6\nx7 = 7", "x = True", "print(1)", "x = a = 1", "for i in [1]: pass",
               "x = [1][0]", "round = 1"]
        for code in bad:
            r = E.run_program(code)
            self.assertFalse(r["ok"], code)

    def test_runtime_errors(self):
        for code in ["x = 1 / 0", "x = 10 ** 100", "x = 2 ** 65", "x = date(2026, 2, 30)", 'x = minutes("25:00")',
                     "x = [1] + 1", "x = add_days(5, 1)", "x = (-8) ** 0.5", "x = max([])", "x = pct(1, 0)"]:
            r = E.run_program(code)
            self.assertFalse(r["ok"], code)
            self.assertEqual(r["stage"], "runtime", (code, r))

    def test_timeout_cheap(self):
        t0 = time.perf_counter()
        r = E.run_program("a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]\n" + "\n".join(f"b{i} = sorted(a + a + a)" for i in range(5)))
        self.assertTrue(r["ok"])
        self.assertLess(time.perf_counter() - t0, 0.05)
        r = E.run_program("x = 99999999999 ** 64")  # base too big for pow cap
        self.assertFalse(r["ok"])
        r = E.run_program("x = 1 + 1", timeout=-1)
        self.assertEqual(r["stage"], "timeout")

    def test_render(self):
        self.assertEqual(E.render_value(Decimal("2.50")), "2.5")
        self.assertEqual(E.render_value(Decimal(1) / Decimal(3)), "0.333333")
        self.assertEqual(E.render_value(Decimal("12000.000")), "12000")
        self.assertEqual(E.render_value(dt.date(2026, 1, 2)), "2026-01-02")
        self.assertEqual(E.render_value([1, Decimal("0.5")]), "[1, 0.5]")


class Grounding(unittest.TestCase):
    def pool(self, t):
        return E.literal_pool(t)[0]

    def g(self, v, t):
        return E.literal_grounded(Decimal(str(v)), self.pool(t))

    def test_basic_and_percent(self):
        t = "Budget is 4,500 USD, error rate 4.8%, tax 10%."
        self.assertTrue(self.g(4500, t))
        self.assertTrue(self.g(4.8, t))
        self.assertTrue(self.g(0.048, t))      # n/100
        self.assertTrue(self.g(1.1, t))        # 1+n/100
        self.assertTrue(self.g(0.9, t))        # 1-n/100
        self.assertFalse(self.g(4, t))          # piece of 4,500 is not in the pool
        self.assertFalse(self.g(500, t))
        self.assertTrue(self.g(60, t))          # unit constant
        self.assertFalse(self.g(61, t))

    def test_full_width(self):
        t = "上限は１２，０００円、残り３．５時間"
        self.assertTrue(self.g(12000, t))
        self.assertTrue(self.g(3.5, t))

    def test_kanji(self):
        t = "期限は二十五日以内、上限は三千五百円、予算は2.5万円、人数は1万2000人、二〇二五年"
        for v in (25, 3500, 25000, 12000, 2025):
            self.assertTrue(self.g(v, t), v)
        self.assertFalse(self.g(3600 + 1, t))
        self.assertFalse(self.g(10000, "万が一の場合は連絡する"))
        self.assertFalse(self.g(100000000, "億劫だ"))
        self.assertTrue(self.g(3, "三人が参加"))
        self.assertFalse(self.g(3, "三角形"))

    def test_months_and_times(self):
        t = "Deadline: March 5, meeting 14:39 - 16:05."
        self.assertTrue(self.g(3, t))
        self.assertTrue(self.g(14, t) and self.g(39, t))
        self.assertFalse(self.g(879, t))  # minutes since midnight must come from minutes("14:39")
        self.assertEqual(E.g3_grounding('a = minutes("14:39")\nb = minutes("16:05") - a', t), [])
        self.assertEqual(E.g3_grounding('a = minutes("15:00")', t), ["'15:00'"])
        self.assertEqual(E.g3_grounding('a = minutes("15:00")', "午後3時に開始"), [])

    def test_id_numbers_removed(self):
        t = "Rule R53 applies. Item SKU-4471 costs 20. Version v4.16.9. cache-6 hit. §2.1 says 30 days. 第14条 applies. #442"
        for v in (53, 4471, 4.16, 9, 6, 2.1, 14, 442):
            self.assertFalse(self.g(v, t), v)
        self.assertTrue(self.g(20, t))
        t2 = "Rule R53 applies; the limit is 53."
        self.assertTrue(self.g(53, t2))  # also occurs outside an identifier

    def test_dates(self):
        t = "Invoice dated 2026-03-14, due within 45 days."
        self.assertEqual(E.g3_grounding("d = add_days(date(2026, 3, 14), 45)", t), [])
        self.assertEqual(E.g3_grounding("d = add_days(date(2026, 3, 14), 46)", t), ["46"])


class Guards(unittest.TestCase):
    def chk(self, code, facts, text, q=CHOICE, codes=("A", "B", "C")):
        return E.check_program(code, facts, text, q, list(codes))

    def test_pass(self):
        r = self.chk("a = 120 * 3\nb = a - 50", ["b"], "3 seats at 120, discount 50")
        self.assertTrue(r["pass"], r)
        self.assertEqual(r["facts"], [("b", 310)])

    def test_boolean_fact(self):
        r = self.chk("ok = 120 * 3 <= 400", ["ok"], "3 seats at 120, budget 400", q=NOUL, codes=())
        self.assertFalse(r["g5"]); self.assertFalse(r["pass"])
        r = self.chk("ok = [120 > 100, 3 > 4]", ["ok"], "3 seats at 120, budget 100", q=NOUL, codes=())
        self.assertFalse(r["g5"])

    def test_option_label_fact(self):
        r = self.chk("basic = 12.34 * 2", ["basic"], "Basic $12.34", q=CHOICE)        # name = option label
        self.assertFalse(r["g5"])
        r = self.chk("price = 12.34", ["price"], "Basic $12.34", q=CHOICE)           # value = option description number
        self.assertFalse(r["g5"])
        r = self.chk("n = 2 + 2", ["n"], "2 and 2", q=NUMCHOICE)                     # value = numeric option label
        self.assertFalse(r["g5"])
        r = self.chk("n = 2 + 0", ["n"], "2 items", q=SCORE, codes=())               # score ids 0..2
        self.assertFalse(r["g5"])
        r = self.chk("a = 2 + 7", ["a"], "2 items", q=SCORE, codes=())
        self.assertTrue(r["g5"], r)
        r = self.chk("pro_cost = 2 + 7", ["pro_cost"], "2 items", q=CHOICE)        # name merely contains a label: allowed
        self.assertTrue(r["g5"], r)
        r = self.chk("r53 = 2 + 7", ["r53"], "2 items", q=CHOICE)                  # option id as name
        self.assertFalse(r["g5"], r)

    def test_date_option_fact(self):
        q = {"type": "choice", "instructions": "支払期日はいつか。",
             "criteria": {"2025-09-02": "2025年9月2日（火）", "2025-09-03x": "2025年9月3日（水）"}}
        r = self.chk("d = add_days(date(2025, 7, 20), 45)", ["d"], "2025年7月20日 45日", q=q, codes=("a", "b"))
        self.assertFalse(r["g5"], r)
        q2 = {"type": "choice", "instructions": "When?", "criteria": {"x": "Sep 2, 2025", "y": "3 September 2025"}}
        self.assertFalse(self.chk("d = add_days(date(2025, 7, 20), 45)", ["d"], "2025-07-20 45", q=q2)["g5"])
        self.assertFalse(self.chk("d = add_days(date(2025, 7, 20), 44)", ["d"], "2025-07-20 44", q=q2)["g5"])  # 09-02 = option x
        self.assertTrue(self.chk("d = add_days(date(2025, 7, 20), 40)", ["d"], "2025-07-20 40", q=q2)["g5"])   # 08-29: no option

    def test_decision_encoding_bypass(self):
        t = "a is 3, b is 5, c is 7"
        bad = ["x = 1 if 3 < 5 else 0",                         # audit B1
               "a = 3\nb = 5\nx = 1 if a < b else 0",
               "c = 3 < 5\nx = 7 if c else 2",                  # comparison upstream of a non-constant if
               "d = 3 < 5\nx = d * 7",                          # bool arithmetic
               "x = 7 if 3 > 5 or 5 > 3 else 3",
               "y = 3 - 5\nz = y + 7\nx = z if z >= 0 else 0",
               "x = 3 and 5",
               "x = 7 if not 3 else 5",
               "x = (3 < 5) + 0"]
        for code in bad:
            r = self.chk(code, ["x"], t, q=NOUL, codes=())
            self.assertFalse(r["g5"], (code, r))
        ok = ["x = max(3, 5) - min(3, 7)", "c = 3 < 5\nx = 5 * 7"]     # min/max allowed; unrelated comparison not in chain
        for code in ok:
            r = self.chk(code, ["x"], t, q=NOUL, codes=())
            self.assertTrue(r["g5"], (code, r))

    def test_ungrounded_and_id(self):
        r = self.chk("x = 53 * 2", ["x"], "Apply rule R53 to 2 items")
        self.assertFalse(r["g3"]); self.assertEqual(r["ungrounded"], ["53"])

    def test_g4(self):
        r = self.chk("x = 1000 ** 4 + 1", ["x"], "count")
        self.assertFalse(r["g4"])
        r = self.chk("x = date(2026, 1, 1)", ["x"], "2026")
        self.assertTrue(r["g4"])

    def test_undefined_fact(self):
        r = self.chk("x = 1", ["y"], "1")
        self.assertFalse(r["g2"])


class Format(unittest.TestCase):
    def test_parse(self):
        p = F.parse_program("PLAN: total cost vs budget\ncost = 3 * 120\nleft = 400 - cost\nFACTS: cost, left")
        self.assertTrue(p["ok"]); self.assertEqual(p["facts"], ["cost", "left"]); self.assertEqual(len(p["lines"]), 2)
        self.assertTrue(F.parse_program("PLAN: none")["none"])
        self.assertFalse(F.parse_program("PLAN: x\ncost = 3 * 120\n")["ok"])  # truncated
        self.assertFalse(F.parse_program("PLAN: x\nFACTS: a")["ok"])

    def test_append(self):
        s = F.append_facts("state", [("a", "1")])
        self.assertEqual(s, "state\n\n[Computed facts]\na = 1")

    def test_numeric_tokens(self):
        self.assertEqual(F.numeric_token_count("on 2026-03-01 at 09:30 pay 1,200"), 3)


ACCEPT = [
    "PLAN: none",
    "PLAN: \ncost = 3 * 120\nFACTS: cost",
    "PLAN: compute remaining budget after 3 seats\ncost = 3*120\nleft = 400 - cost\nFACTS: cost, left",
    "PLAN: 日付の差を計算する\nd = days_between(date(2026, 3, 1), date(2026, 4, 2))\nFACTS: d",
    'PLAN: shift length\nm = minutes("16:05") - minutes("9:30")\nh = round(m / 60, 2)\nFACTS: m, h',
    "PLAN: tiers\nx = 4.8 if 3 < 5 and not 2 >= 9 or 1 == 1 else -2\nl = sorted([3, 1, 2])\ns = sum(l) // 2 % 5 ** 2\nFACTS: x, s",
    "PLAN: p\na = 1\nb = 2\nc = 3\nd = 4\ne = 5\nf = pct(a, b)\nFACTS: a, b, c, d, e, f",
]
REJECT = [
    "PLAN: none\n",                                  # trailing text after none
    "cost = 3 * 120\nFACTS: cost",                  # no plan
    "PLAN: " + "x" * 151 + "\ncost = 1\nFACTS: cost",  # plan too long
    "PLAN: two\nlines\ncost = 1\nFACTS: cost",       # newline in plan -> 'lines' is not a statement
    "PLAN: p\nFACTS: a",                             # no code line
    "PLAN: p\na = 1\nb = 2\nc = 3\nd = 4\ne = 5\nf = 6\ng = 7\nFACTS: a",  # 7 lines
    "PLAN: p\nimport os\nFACTS: a",
    "PLAN: p\na = os.system(1)\nFACTS: a",
    "PLAN: p\na = print(1)\nFACTS: a",
    'PLAN: p\na = "abc"\nFACTS: a',
    'PLAN: p\na = minutes("abc")\nFACTS: a',
    "PLAN: p\na = [i for i in x]\nFACTS: a",
    "PLAN: p\na = 1,000\nFACTS: a",
    "PLAN: p\na = 1\nFACTS: a\n",
    "PLAN: p\nA = 1\nFACTS: A",
    "PLAN: p\na = True\nFACTS: a",
    "PLAN: p\na = x[0]\nFACTS: a",
]


class Grammar(unittest.TestCase):
    def test_accept(self):
        for s in ACCEPT:
            self.assertTrue(G.accepts(s), s)
            p = F.parse_program(s)
            self.assertTrue(p["ok"], (s, p))

    def test_reject(self):
        for s in REJECT:
            self.assertFalse(G.accepts(s), s)

    def test_grammar_code_runs(self):
        for s in ACCEPT[1:]:
            p = F.parse_program(s)
            r = E.run_program(p["code"])
            self.assertTrue(r["ok"], (s, r))


class A2Rule(unittest.TestCase):
    def test_match_rule(self):
        import pool as PL
        m = PL.Meta("ok", nums=[360, 9.12, 1720, 1360, 50], dates=[dt.date(2026, 3, 1)], named={"remaining": 360, "est": 9.12})
        self.assertEqual(m.a2([("remaining_budget", 360), ("ratio", Decimal("39.47"))])["status"], ["verified", "unmatched"])
        r = m.a2([("remaining_budget", 360), ("ratio", Decimal("39.47"))])
        self.assertTrue(r["a2"]); self.assertFalse(r["a2_strict"])
        self.assertFalse(m.a2([("remaining", 361), ("x", 360)])["a2"])          # name match, wrong value -> contradicted
        self.assertFalse(m.a2([("ratio", Decimal("39.47"))])["a2"])             # nothing verified
        self.assertTrue(m.a2([("pct_used", Decimal("5000"))])["a2"])            # 100 * 50: percent vs fraction
        self.assertTrue(m.a2([("d", dt.date(2026, 3, 1)), ("l", [360, 50])])["a2_strict"])
        self.assertFalse(m.a2([("l", [360, 51])])["a2"])
        self.assertTrue(m.a2([("x", Decimal("9.1200000001"))])["a2"])           # rel 1e-6

    def test_regen_real_item(self):
        import pool as PL
        pool = PL.load_pool()
        r = next(x for x in pool if x["template_id"] == "b.router.budget_gate" and (x.get("meta") or {}).get("seed"))
        m = PL.meta_for(r)
        self.assertEqual(m.status, "ok")
        self.assertIn("remaining", m.named)
        self.assertNotIn("cap", PL.meta_for(next(x for x in pool if x["template_id"] == "p3.sched.skill_capacity")).named)


if __name__ == "__main__":
    unittest.main()
