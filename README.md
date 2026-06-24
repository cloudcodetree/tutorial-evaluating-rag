# Evaluating RAG

Companion code for [cloudcodetree.com/tutorials/evaluating-rag](https://cloudcodetree.com/tutorials/evaluating-rag/).

Every other tutorial in this track ended with "tune it by measuring." This is the
measuring. Build a fixed **golden set** of queries with known-relevant docs, then
score retrieval with **Hit@k** and **MRR** so "is this change better?" becomes a
number instead of a vibe — and an A/B you can run on every change.

```bash
git clone https://github.com/cloudcodetree/tutorial-evaluating-rag && cd tutorial-evaluating-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git checkout step-01     # then step-02, step-03
python eval.py
```

## Steps (and what each adds)

| Step | What you add | See the diff |
|---|---|---|
| `step-01` | A golden set + Hit@1 for a baseline | — |
| `step-02` | MRR and Hit@3 (rank-aware metrics) | [step-01…step-02](https://github.com/cloudcodetree/tutorial-evaluating-rag/compare/step-01...step-02) |
| `step-03` | An A/B harness: baseline vs reranked | [step-02…step-03](https://github.com/cloudcodetree/tutorial-evaluating-rag/compare/step-02...step-03) |

`main` is the finished version.
