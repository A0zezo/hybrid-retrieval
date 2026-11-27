# hybrid-retrieval

Hybrid search from scratch: BM25 and TF-IDF cosine similarity, fused with Reciprocal Rank Fusion (RRF), evaluated on labeled queries with hit@1 and MRR. A minimal, dependency-free version of what production RAG retrieval stacks do when they combine lexical and keyword retrievers.

## Files
- `retrieval.py` - tokenizer, `Tfidf` and `BM25` rankers, `rrf()` fusion, 15-document corpus, 8 labeled queries, evaluation harness
- `tests/` - 4 pytest cases

## Quickstart
```
python retrieval.py
pytest tests -q
```

## Real output (from `python retrieval.py` on this machine)

```
method               hit@1   MRR   
------------------------------------
TF-IDF cosine        0.88    0.906 
BM25                 0.88    0.906 
Hybrid (RRF k=60)    0.88    0.906 

Example - query: 'combining results from two retrievers' (want doc8)
  1. doc8   rrf=0.0328  Reciprocal rank fusion combines ranked lists from multiple r
  2. doc6   rrf=0.0323  Cosine similarity measures the angle between two vectors
  3. doc1   rrf=0.0317  Python is a popular programming language for data science an
```

## Honest reading of the numbers
On this small 15-document corpus all three methods tie (one query misses at rank 1 for all of them). That is expected: hybrid fusion pays off on larger, noisier corpora where lexical and keyword methods fail on *different* queries. The value here is the working, tested machinery - swap in your own corpus and queries to see the methods diverge.

## Limits
- Both retrievers here are lexical (no dense embeddings), so the hybrid is BM25+TF-IDF, not sparse+dense.
- No stemming or stopword removal; `k1=1.5, b=0.75, k=60` are the standard defaults.
