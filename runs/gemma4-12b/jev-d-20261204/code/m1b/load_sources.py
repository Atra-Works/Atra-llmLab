"""Stage 1: load TRAIN splits into a unified raw-item shape -> interm/raw.jsonl (+ counts).
raw item: {sid, src, license, doc, state, q, gold (float|None), gold_str, dec, unit, options (list|None), gold_letter, category}
Run with python -I."""
import ast, collections, glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import parse_num, decimals_of, write_jsonl, HERE

R = os.path.join(HERE, "raw"); OUT = os.path.join(HERE, "interm"); os.makedirs(OUT, exist_ok=True)
NUMINA_KEEP = {"cn_k12", "gsm8k", "synthetic_math"}  # excluded: amc_aime, olympiads, aops_forum, math (competition), orca_math (plan excl.)
rows, cnt = [], collections.Counter()


def add(src, lic, sid, q, gold_str, state=None, doc=None, options=None, gold_letter=None, category=None, unit=""):
    g = parse_num(gold_str)
    cnt[src + ":read"] += 1
    if g is None and options is None:
        cnt[src + ":drop_nonnumeric"] += 1; return
    rows.append(dict(sid=f"{src}:{sid}", src=src, license=lic, doc=doc, state=state, q=q.strip(), gold=g, gold_str=str(gold_str),
                     dec=decimals_of(gold_str) if g is not None else 0, unit=unit, options=options, gold_letter=gold_letter, category=category))


# GSM8K
d = pd.read_parquet(f"{R}/openai_gsm8k/main/train-00000-of-00001.parquet")
for i, r in d.iterrows():
    add("gsm8k", "MIT", i, r.question, r.answer.split("####")[-1].strip().replace(",", ""))


def parse_opts_mathqa(s):
    parts = re.split(r"(?:^|,)\s*([a-e])\s*\)\s*", s)
    o = {parts[i]: parts[i + 1].strip().strip(",").strip() for i in range(1, len(parts) - 1, 2)}
    return [o.get(k) for k in "abcde"] if len(o) == 5 else None


d = pd.read_parquet(f"{R}/allenai_math_qa/default/train/0000.parquet")
for i, r in d.iterrows():
    o = parse_opts_mathqa(r.options)
    if not o: cnt["mathqa:drop_opts"] += 1; continue
    gi = "abcde".index(r.correct)
    add("mathqa", "Apache-2.0", i, r.Problem, o[gi], options=o, gold_letter=gi, category=r.category)

d = pd.read_parquet(f"{R}/deepmind_aqua_rat/raw/train-00000-of-00001.parquet")
for i, r in d.iterrows():
    o = [re.sub(r"^[A-E]\s*\)", "", x).strip() for x in r.options]
    if len(o) != 5 or r.correct not in "ABCDE": cnt["aqua:drop_opts"] += 1; continue
    gi = "ABCDE".index(r.correct)
    add("aqua", "Apache-2.0", i, r.question, o[gi], options=o, gold_letter=gi)

# NuminaMath-TIR with source metadata from NuminaMath-CoT
cot = pd.concat([pd.read_parquet(f, columns=["source", "problem"]) for f in glob.glob(f"{R}/AI-MO_NuminaMath-CoT/data/train*")]).drop_duplicates("problem")
d = pd.read_parquet(f"{R}/AI-MO_NuminaMath-TIR/data/train-00000-of-00001.parquet").merge(cot, on="problem", how="left")


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    j, dep = i + 7, 1
    while j < len(s) and dep:
        dep += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    a = s[i + 7:j - 1]
    m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", a)
    return f"{m.group(1)}/{m.group(2)}" if m else a


for i, r in d.iterrows():
    if r.source not in NUMINA_KEEP: cnt[f"numina_tir:drop_source_{r.source}"] += 1; continue
    b = boxed(r.solution)
    if b is None or not re.fullmatch(r"-?[\d.,]+|-?\d+/\d+", b.strip()): cnt["numina_tir:drop_nonnumeric"] += 1; continue
    add("numina_tir", "Apache-2.0", i, r.problem, b.strip(), category=r.source)


def table_txt(t):
    return "\n".join(" | ".join(str(c) for c in row) for row in t)


def fin_gold(ans, exe):
    a = parse_num(str(ans).replace("%", "")) if ans not in (None, "") else None
    if a is None:
        return None, ""
    pct = "%" in str(ans)
    if exe is not None and isinstance(exe, (int, float)):
        ok = abs(a - exe) <= 0.02 * max(1, abs(a)) or (pct and abs(a - 100 * exe) <= 0.02 * max(1, abs(a)))
        if not ok: return None, ""
    return str(ans).replace("%", "").replace("$", "").replace(",", "").strip(), ("%" if pct else "")


for x in json.load(open(f"{R}/finqa/train.json")):
    g, u = fin_gold(x["qa"].get("answer"), x["qa"].get("exe_ans"))
    doc = x["filename"]
    st = " ".join(x["pre_text"]) + "\n\n" + table_txt(x["table"]) + "\n\n" + " ".join(x["post_text"])
    if g is None: cnt["finqa:read"] += 1; cnt["finqa:drop_gold"] += 1; continue
    add("finqa", "MIT (code repo) / CC-BY-4.0 (HF card)", x["id"], x["qa"]["question"], g, state=st, doc=doc, unit=u)

for x in json.load(open(f"{R}/convfinqa/data/train.json")):
    a = x["annotation"]; turns = a["dialogue_break"]; ex = a["exe_ans_list"]
    if isinstance(turns, str): turns = ast.literal_eval(turns); ex = ast.literal_eval(ex)
    st = " ".join(x["pre_text"]) + "\n\n" + table_txt(x["table"]) + "\n\n" + " ".join(x["post_text"])
    hist = "\n".join(f"Q: {t}\nA: {round(v, 4) if isinstance(v, float) else v}" for t, v in zip(turns[:-1], ex[:-1]))
    v = ex[-1]
    if not isinstance(v, (int, float)): cnt["convfinqa:read"] += 1; cnt["convfinqa:drop_gold"] += 1; continue
    gs = f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.2f}".rstrip("0").rstrip(".")
    add("convfinqa", "MIT", x["id"], turns[-1], gs, state=st + ("\n\nConversation so far:\n" + hist if hist else ""), doc=x["filename"])

SC = {"": "", "percent": "%", "thousand": " thousand", "million": " million", "billion": " billion"}
for dct in json.load(open(f"{R}/next-tat_TAT-QA/tatqa_dataset_train.json")):
    st = "\n".join(p["text"] for p in sorted(dct["paragraphs"], key=lambda p: p["order"])) + "\n\n" + table_txt(dct["table"]["table"])
    for q in dct["questions"]:
        if q["answer_type"] not in ("arithmetic", "count"):
            cnt["tatqa:read"] += 1; cnt["tatqa:drop_type"] += 1; continue
        add("tatqa", "CC-BY-4.0", q["uid"], q["question"], str(q["answer"]), state=st, doc=dct["table"]["uid"], unit=SC.get(q["scale"], ""))

write_jsonl(f"{OUT}/raw.jsonl", rows)
for s in sorted({r["src"] for r in rows}): cnt[s + ":kept"] = sum(r["src"] == s for r in rows)
json.dump(dict(sorted(cnt.items())), open(f"{OUT}/load_counts.json", "w"), indent=1)
print(json.dumps(dict(sorted(cnt.items())), indent=1))
