"""Step 1: the smallest useful eval. For each query in the golden set, retrieve
with the bi-encoder and check whether the known-relevant doc came back at #1.
Hit@1 = fraction of queries whose right answer is the top result."""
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

hits = 0
print("Bi-encoder over", len(gold), "queries:")
for case in gold:
    ranking = retrieve(case["query"])
    pos = ranking.index(case["relevant"]) + 1
    hits += pos == 1
    print(f"  {case['relevant']:9s} #{pos}")
print(f"\nHit@1 = {hits / len(gold):.2f}")
