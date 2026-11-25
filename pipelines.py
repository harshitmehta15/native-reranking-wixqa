"""The six retrieval setups compared in the blog, written as MongoDB aggregation pipelines.

There are three first stages: keyword ($search), vector ($vectorSearch) and hybrid
($rankFusion of the two). Each one runs with and without $rerank, which gives the 3x2 grid.
"""

TEXT_INDEX = "kb_text"      # MongoDB Search index on title and contents
VECTOR_INDEX = "kb_vector"  # Vector Search index with Automated Embedding on contents

SETUPS = ["keyword", "keyword_rerank", "vector", "vector_rerank", "hybrid", "hybrid_rerank"]
# Hybrid with equal weights, scored for reference next to the tuned hybrid. Not part of the 3x2 grid.
EQUAL_WEIGHTS = (1.0, 1.0)
REFERENCE_SETUPS = ["hybrid_equal", "hybrid_equal_rerank"]
LABELS = {
    "keyword": "Keyword", "keyword_rerank": "Keyword + $rerank",
    "vector": "Vector", "vector_rerank": "Vector + $rerank",
    "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + $rerank",
    "hybrid_equal": "Hybrid 1:1", "hybrid_equal_rerank": "Hybrid 1:1 + $rerank",
}


def keyword(question, k):
    """Full-text search ranked by BM25. Finds articles that use the customer's exact words."""
    return [
        {"$search": {"index": TEXT_INDEX, "text": {"query": question, "path": ["title", "contents"]}}},
        {"$limit": k},
    ]


def vector(question, k):
    """Semantic search. With Automated Embedding, Atlas embeds the question text for us."""
    return [
        {"$vectorSearch": {
            "index": VECTOR_INDEX, "path": "contents", "query": {"text": question},
            "numCandidates": k * 10, "limit": k,
        }},
    ]


def hybrid(question, k, weights):
    """Run keyword and vector search (top k each), merge them with reciprocal rank fusion, keep the top k."""
    w_keyword, w_vector = weights
    return [
        {"$rankFusion": {
            "input": {"pipelines": {"keyword": keyword(question, k), "vector": vector(question, k)}},
            "combination": {"weights": {"keyword": w_keyword, "vector": w_vector}},
        }},
        {"$limit": k},
    ]


def rerank(question, k, model):
    """Native Reranking. A Voyage AI reranker reads the question with each candidate and reorders them."""
    return [
        {"$rerank": {
            "model": model, "query": {"text": question},
            "path": ["title", "contents"], "numDocsToRerank": k,
        }},
    ]


def build(setup, question, k=20, weights=(1.0, 1.0), model="rerank-3"):
    """Return the pipeline for one setup, for example build("vector_rerank", "How do I ...?")."""
    first_stage = setup.removesuffix("_rerank")
    if first_stage == "keyword":
        pipeline = keyword(question, k)
    elif first_stage == "vector":
        pipeline = vector(question, k)
    elif first_stage == "hybrid_equal":
        pipeline = hybrid(question, k, EQUAL_WEIGHTS)
    else:
        pipeline = hybrid(question, k, weights)
    if setup.endswith("_rerank"):
        pipeline = pipeline + rerank(question, k, model)
    return pipeline
