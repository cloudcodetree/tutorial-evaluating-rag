"""Step 2: Hit@1 is brutal - it can't tell '#2' from '#8'. Add Hit@3 (did the
answer make the top 3?) and MRR (mean reciprocal rank = average of 1/rank of the
right answer), which rewards getting the answer higher even when it's not #1."""
from __future__ import annotations
import json, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer

docs = json.loads(pathlib.Path("sample-docs.json").read_text())
gold = json.loads(pathlib.Path("eval-set.json").read_text())
ids = [d["id"] for d in docs]

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
emb = model.encode([d["text"] for d in docs], normalize_embeddings=True)

def retrieve(query):
    scores = emb @ model.encode(query, normalize_embeddings=True)
    return [ids[i] for i in np.argsort(scores)[::-1]]

hit1 = hit3 = mrr = 0.0
print("Bi-encoder over", len(gold), "queries:")
for case in gold:
    pos = retrieve(case["query"]).index(case["relevant"]) + 1
    hit1 += pos == 1
    hit3 += pos <= 3
    mrr += 1 / pos
    print(f"  {case['relevant']:9s} #{pos}")
n = len(gold)
print(f"\nHit@1 = {hit1/n:.2f}   Hit@3 = {hit3/n:.2f}   MRR = {mrr/n:.3f}")
