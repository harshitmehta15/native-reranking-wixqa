"""Retrieval metrics. WixQA lists the articles needed for each ticket, so relevance is yes or no."""
import math


def recall_at(ranked, needed, k=None):
    """Share of the needed articles that appear in the top k (or anywhere, if k is None)."""
    top = ranked if k is None else ranked[:k]
    return len(set(top) & needed) / len(needed) if needed else 0.0


def reciprocal_rank(ranked, needed):
    """1 / rank of the first needed article, or 0 if none was found. Averaged over tickets, this is MRR."""
    rank = first_hit(ranked, needed)
    return 1.0 / rank if rank else 0.0


def ndcg_at(ranked, needed, k=10):
    """Rewards putting every needed article near the top. 1.0 means they all came first."""
    dcg = sum(1 / math.log2(i + 2) for i, doc in enumerate(ranked[:k]) if doc in needed)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(needed), k)))
    return dcg / ideal if ideal else 0.0


def first_hit(ranked, needed):
    """Rank (starting at 1) of the first needed article, or None if it was never retrieved."""
    for i, doc in enumerate(ranked):
        if doc in needed:
            return i + 1
    return None


def percentile(values, p):
    """Nearest-rank percentile, for example percentile(latencies, 95)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))]
