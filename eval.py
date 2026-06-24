"""Step 3: the payoff. Wrap scoring in a function and run it on TWO retrievers -
the bi-encoder alone, and the bi-encoder plus a cross-encoder reranker - over the
same golden set. Now 'is reranking worth it?' is a number you can see move."""
from __future__ import annotations
import json, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

docs = json.loads(pathlib.Path("sample-docs.json").read_text())
gold = json.loads(pathlib.Path("eval-set.json").read_text())
ids = [d["id"] for d in docs]
texts = [d["text"] for d in docs]

bi = SentenceTransformer("BAAI/bge-small-en-v1.5")
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
emb = bi.encode(texts, normalize_embeddings=True)

def bi_only(query):
    scores = emb @ bi.encode(query, normalize_embeddings=True)
    return [ids[i] for i in np.argsort(scores)[::-1]]

def bi_rerank(query, pool=8):
    shortlist = [ids.index(x) for x in bi_only(query)[:pool]]
    ce_scores = ce.predict([(query, docs[i]["text"]) for i in shortlist])
    return [ids[i] for i, _ in sorted(zip(shortlist, ce_scores), key=lambda x: x[1], reverse=True)]

def score(ranker):
    hit1 = hit3 = mrr = 0.0
    for case in gold:
        pos = ranker(case["query"]).index(case["relevant"]) + 1
        hit1 += pos == 1; hit3 += pos <= 3; mrr += 1 / pos
    n = len(gold)
    return hit1 / n, hit3 / n, mrr / n

print(f"{'retriever':12s} {'Hit@1':>6} {'Hit@3':>6} {'MRR':>6}")
for name, ranker in [("bi-encoder", bi_only), ("bi+rerank", bi_rerank)]:
    h1, h3, mr = score(ranker)
    print(f"{name:12s} {h1:>6.2f} {h3:>6.2f} {mr:>6.3f}")
