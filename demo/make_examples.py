"""Build demo/examples.json from the adjudicated gold set (data/parlamint/annotated/final_gold_150.csv).

Each example is a real Verkhovna Rada excerpt: the context shown to annotators + the annotated sentence.
Picks persuasive sentences that together cover as many different techniques as possible, plus a few neutral ones.
Run from the repo root: python demo/make_examples.py
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from app import split_sentences  # the demo's own splitter: the gold sentence must come out of it unchanged

N_PERSUASIVE, N_NEUTRAL, MAX_CHARS = 9, 3, 650
ROOT = Path(__file__).resolve().parents[1]

gold = pd.read_csv(ROOT / "data/parlamint/annotated/final_gold_150.csv")
gold["labels"] = gold["labels"].map(ast.literal_eval)
gold["date"] = gold["id"].str.extract(r"_(\d{4}-\d{2}-\d{2})")[0]
gold["text"] = (gold["context"].fillna("") + " " + gold["content_uk"]).str.strip()
ok = gold["context"].notna() & (gold["text"].str.len() <= MAX_CHARS)
ok &= [s.strip() in split_sentences(t) for s, t in zip(gold["content_uk"], gold["text"])]
cand = gold[ok]

picked, seen = [], set()
# persuasive: greedily take the sentence that adds the most techniques not shown yet (more labels first on ties)
pool = cand[cand["labels"].map(len) > 0].copy()
while len(picked) < N_PERSUASIVE and len(pool):
    gain = pool["labels"].map(lambda ls: (len(set(ls) - seen), len(ls)))
    best = gain.idxmax()
    picked.append(best)
    seen |= set(pool.loc[best, "labels"])
    pool = pool.drop(best)
picked += cand[cand["labels"].map(len) == 0].sample(N_NEUTRAL, random_state=42).index.tolist()

examples = [{"id": r.id, "date": r.date, "text": r.text, "sentence": r.content_uk.strip(), "gold": r.labels}
            for r in gold.loc[picked].sort_values("date").itertuples()]
(Path(__file__).parent / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(examples)} examples, {len(seen)} distinct techniques:", sorted(seen))
