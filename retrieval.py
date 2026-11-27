"""Hybrid retrieval: BM25 + TF-IDF cosine fused with Reciprocal Rank Fusion.

Compares BM25 alone, TF-IDF alone and the RRF hybrid on labeled queries,
using hit@1 and MRR - a minimal version of what production RAG systems do.
"""
import math
import re
from collections import Counter

CORPUS = [
    ("doc1", "Python is a popular programming language for data science and machine learning"),
    ("doc2", "Retrieval augmented generation combines a retriever with a language model"),
    ("doc3", "BM25 is a probabilistic ranking function used in information retrieval"),
    ("doc4", "Vector databases store embeddings for semantic similarity search"),
    ("doc5", "FastAPI is a modern web framework for building APIs with Python"),
    ("doc6", "Cosine similarity measures the angle between two vectors"),
    ("doc7", "Fine tuning adapts a pretrained language model to a downstream task"),
    ("doc8", "Reciprocal rank fusion combines ranked lists from multiple retrievers"),
    ("doc9", "Tokenization splits text into tokens before feeding a language model"),
    ("doc10", "Gradient descent optimizes neural network weights by following the gradient"),
    ("doc11", "A decision tree splits data on feature thresholds to classify samples"),
    ("doc12", "Embeddings map words and sentences to dense vectors of numbers"),
    ("doc13", "The F1 score balances precision and recall in a single metric"),
    ("doc14", "Prompt engineering designs inputs that steer language model outputs"),
    ("doc15", "Docker containers package an application with its dependencies"),
]

QUERIES = [
    ("how does retrieval augmented generation work", "doc2"),
    ("ranking function for search", "doc3"),
    ("combining results from two retrievers", "doc8"),
    ("dense vector representations of text", "doc12"),
    ("precision and recall combined metric", "doc13"),
    ("building web APIs in python", "doc5"),
    ("similarity between vectors", "doc6"),
    ("steering model behavior with prompts", "doc14"),
]


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class Tfidf:
    def __init__(self, docs):
        self.toks = [tokenize(d) for d in docs]
        df = Counter()
        for t in self.toks:
            for term in set(t):
                df[term] += 1
        self.idf = {term: math.log((1 + len(docs)) / (1 + c)) + 1 for term, c in df.items()}

    def _vec(self, tokens):
        tf = Counter(tokens)
        return {t: (c / len(tokens)) * self.idf.get(t, 0) for t, c in tf.items()}

    def rank(self, query):
        qv = self._vec(tokenize(query))
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1e-9
        scores = []
        for i, t in enumerate(self.toks):
            dv = self._vec(t)
            dn = math.sqrt(sum(v * v for v in dv.values())) or 1e-9
            dot = sum(qv.get(k, 0) * dv.get(k, 0) for k in qv)
            scores.append((i, dot / (qn * dn)))
        return sorted(scores, key=lambda s: -s[1])


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [tokenize(d) for d in docs]
        self.avgdl = sum(len(t) for t in self.toks) / len(self.toks)
        df = Counter()
        for t in self.toks:
            for term in set(t):
                df[term] += 1
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def rank(self, query):
        q = tokenize(query)
        scores = []
        for i, t in enumerate(self.toks):
            tf = Counter(t)
            dl = len(t)
            s = sum(
                self.idf.get(term, 0) * (tf[term] * (self.k1 + 1))
                / (tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                for term in q
            )
            scores.append((i, s))
        return sorted(scores, key=lambda s: -s[1])


def rrf(*rankings, k=60):
    score = Counter()
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking):
            score[i] += 1 / (k + rank + 1)
    return score.most_common()


def evaluate(rank_fn, queries):
    hits, rr = 0, 0.0
    for q, want in queries:
        order = [CORPUS[i][0] for i, _ in rank_fn(q)]
        if order[0] == want:
            hits += 1
        rr += 1 / (order.index(want) + 1)
    return hits / len(queries), rr / len(queries)


def main():
    docs = [d for _, d in CORPUS]
    tfidf, bm25 = Tfidf(docs), BM25(docs)
    methods = {
        "TF-IDF cosine": lambda q: tfidf.rank(q),
        "BM25": lambda q: bm25.rank(q),
        "Hybrid (RRF k=60)": lambda q: rrf(tfidf.rank(q), bm25.rank(q)),
    }
    print(f"{'method':20} {'hit@1':7} {'MRR':6}")
    print("-" * 36)
    for name, fn in methods.items():
        h, m = evaluate(fn, QUERIES)
        print(f"{name:20} {h:<7.2f} {m:<6.3f}")
    q, want = QUERIES[2]
    print(f"\nExample - query: {q!r} (want {want})")
    for rank, (i, s) in enumerate(rrf(tfidf.rank(q), bm25.rank(q))[:3]):
        print(f"  {rank+1}. {CORPUS[i][0]:6} rrf={s:.4f}  {CORPUS[i][1][:60]}")


if __name__ == "__main__":
    main()
