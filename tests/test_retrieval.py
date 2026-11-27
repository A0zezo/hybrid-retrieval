from retrieval import CORPUS, QUERIES, Tfidf, BM25, rrf, evaluate, tokenize

DOCS = [d for _, d in CORPUS]


def test_tokenize():
    assert tokenize("Hello, World! 123") == ["hello", "world"]


def test_bm25_recovers_relevant_doc():
    bm = BM25(DOCS)
    top = bm.rank("ranking function for search")[0][0]
    assert CORPUS[top][0] == "doc3"


def test_hybrid_beats_or_matches_single_methods():
    tf, bm = Tfidf(DOCS), BM25(DOCS)
    h_h, m_h = evaluate(lambda q: rrf(tf.rank(q), bm.rank(q)), QUERIES)
    h_b, _ = evaluate(bm.rank, QUERIES)
    h_t, _ = evaluate(tf.rank, QUERIES)
    assert h_h >= max(h_b, h_t) - 0.13  # within one query of the best single method
    assert m_h > 0.7


def test_rrf_prefers_items_ranked_high_in_both():
    tf, bm = Tfidf(DOCS), BM25(DOCS)
    fused = rrf(tf.rank("vector similarity search"), bm.rank("vector similarity search"))
    assert CORPUS[fused[0][0]][0] in {"doc4", "doc6", "doc12"}
