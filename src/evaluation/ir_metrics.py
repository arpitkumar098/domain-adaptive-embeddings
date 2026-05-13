"""
Information Retrieval Metrics
==============================
Implements standard IR evaluation metrics used in academic research.

These are the metrics that information retrieval researchers use —
knowing them shows you've read the literature.

Metric explanations:

NDCG@k (Normalized Discounted Cumulative Gain):
    - THE primary metric for ranking quality
    - Measures: "Are the most relevant docs ranked highest?"
    - Discounts relevance by position (rank 1 matters most)
    - Normalized to [0, 1] where 1 = perfect ranking
    - Why it's better than precision: it cares about ORDER, not just presence

MRR (Mean Reciprocal Rank):
    - Measures: "Where does the FIRST relevant result appear?"
    - If first relevant result is at rank 3 → RR = 1/3
    - Averaged across all queries
    - Good for: navigational queries where user wants ONE answer

MAP@k (Mean Average Precision):
    - Measures: "How well does it find ALL relevant docs?"
    - Computes precision at each relevant document's position
    - Averaged across positions, then across queries
    - Good for: comprehensive retrieval where you need everything

Recall@k:
    - Simplest metric: "What fraction of relevant docs are in top-k?"
    - Recall@1 is very strict; Recall@20 is lenient
    - Good for: understanding coverage at different cutoffs
"""

import numpy as np
from typing import Optional


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, float],
    k: int,
) -> float:
    """
    Compute NDCG@k for a single query.
    
    Args:
        retrieved_ids: Ordered list of retrieved document IDs
        relevant_ids: Dict of {doc_id: relevance_score} for relevant docs
        k: Cutoff position
        
    Returns:
        NDCG@k score in [0, 1]
    """
    # DCG: sum of relevance / log2(rank + 1)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        rel = relevant_ids.get(doc_id, 0.0)
        dcg += rel / np.log2(i + 2)  # i+2 because rank is 1-indexed

    # Ideal DCG: sort by relevance, compute DCG
    ideal_rels = sorted(relevant_ids.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))

    if idcg == 0:
        return 0.0

    return dcg / idcg


def mrr_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, float],
    k: int,
) -> float:
    """
    Compute MRR (Mean Reciprocal Rank) at k for a single query.
    
    Args:
        retrieved_ids: Ordered list of retrieved document IDs
        relevant_ids: Dict of relevant doc IDs
        k: Cutoff position
        
    Returns:
        Reciprocal rank (1/position of first relevant doc), 0 if none found
    """
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def average_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, float],
    k: int,
) -> float:
    """
    Compute Average Precision at k for a single query.
    
    AP = (1/|relevant|) * sum(precision@i * rel(i)) for i in 1..k
    
    Args:
        retrieved_ids: Ordered list of retrieved document IDs
        relevant_ids: Dict of relevant doc IDs
        k: Cutoff position
        
    Returns:
        Average precision score
    """
    num_relevant = len(relevant_ids)
    if num_relevant == 0:
        return 0.0

    hits = 0
    sum_precision = 0.0

    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            hits += 1
            sum_precision += hits / (i + 1)

    return sum_precision / min(num_relevant, k)


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, float],
    k: int,
) -> float:
    """
    Compute Recall@k for a single query.
    
    Args:
        retrieved_ids: Ordered list of retrieved document IDs
        relevant_ids: Dict of relevant doc IDs
        k: Cutoff position
        
    Returns:
        Fraction of relevant docs found in top-k
    """
    if not relevant_ids:
        return 0.0

    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: dict[str, float],
    k: int,
) -> float:
    """
    Compute Precision@k for a single query.
    
    Args:
        retrieved_ids: Ordered list of retrieved document IDs
        relevant_ids: Dict of relevant doc IDs
        k: Cutoff position
        
    Returns:
        Fraction of top-k results that are relevant
    """
    if k == 0:
        return 0.0

    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / k


def document_recall_at_k(
    retrieved_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """
    Compute document-level Recall@k.
    
    Unlike chunk-level recall, this collapses chunk IDs to their parent
    document IDs before computing recall. This is more meaningful when
    each document produces multiple chunks — finding ANY chunk from a
    relevant document counts as a hit.
    
    Chunk IDs are expected in format: "{doc_id}_chunk_{index}"
    
    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs
        relevant_doc_ids: Set of relevant document IDs
        k: Cutoff position
        
    Returns:
        Fraction of relevant DOCUMENTS found in top-k
    """
    if not relevant_doc_ids:
        return 0.0

    # Extract doc_id from chunk_id (format: "{doc_id}_chunk_{index}")
    retrieved_docs = set()
    for chunk_id in retrieved_ids[:k]:
        parts = chunk_id.rsplit("_chunk_", 1)
        doc_id = parts[0] if len(parts) == 2 else chunk_id
        retrieved_docs.add(doc_id)

    hits = len(retrieved_docs & relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def compute_all_metrics(
    all_retrieved: dict[str, list[str]],
    all_relevant: dict[str, dict[str, float]],
    k_values: list[int] = [1, 5, 10, 20],
) -> dict[str, float]:
    """
    Compute all IR metrics across all queries.
    
    Args:
        all_retrieved: {query_id: [ordered list of retrieved doc IDs]}
        all_relevant: {query_id: {doc_id: relevance_score}}
        k_values: List of k cutoffs to evaluate
        
    Returns:
        Dict of metric_name -> score (averaged across queries)
    """
    metrics = {}
    query_ids = list(all_retrieved.keys())
    n_queries = len(query_ids)

    if n_queries == 0:
        return metrics

    for k in k_values:
        ndcg_scores = []
        mrr_scores = []
        ap_scores = []
        recall_scores = []
        precision_scores = []

        for qid in query_ids:
            retrieved = all_retrieved.get(qid, [])
            relevant = all_relevant.get(qid, {})

            ndcg_scores.append(ndcg_at_k(retrieved, relevant, k))
            mrr_scores.append(mrr_at_k(retrieved, relevant, k))
            ap_scores.append(average_precision_at_k(retrieved, relevant, k))
            recall_scores.append(recall_at_k(retrieved, relevant, k))
            precision_scores.append(precision_at_k(retrieved, relevant, k))

        metrics[f"NDCG@{k}"] = float(np.mean(ndcg_scores))
        metrics[f"MRR@{k}"] = float(np.mean(mrr_scores))
        metrics[f"MAP@{k}"] = float(np.mean(ap_scores))
        metrics[f"Recall@{k}"] = float(np.mean(recall_scores))
        metrics[f"Precision@{k}"] = float(np.mean(precision_scores))

    return metrics


def bootstrap_confidence_interval(
    scores: list[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a metric.
    
    Why bootstrap? Because:
    - We have a small number of queries (typically 100-500)
    - We can't assume normal distribution
    - Bootstrap gives us non-parametric confidence intervals
    
    Args:
        scores: Per-query metric scores
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (e.g., 0.95 for 95% CI)
        seed: Random seed
        
    Returns:
        (mean, lower_bound, upper_bound)
    """
    rng = np.random.RandomState(seed)
    scores_arr = np.array(scores)
    n = len(scores_arr)

    bootstrap_means = np.array([
        np.mean(rng.choice(scores_arr, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - confidence) / 2
    lower = float(np.percentile(bootstrap_means, alpha * 100))
    upper = float(np.percentile(bootstrap_means, (1 - alpha) * 100))
    mean = float(np.mean(scores_arr))

    return mean, lower, upper


if __name__ == "__main__":
    # Quick test with synthetic data
    print("IR Metrics — Test")
    print("=" * 40)

    # Simulate: 3 queries, each with known relevant docs
    retrieved = {
        "q1": ["d1", "d3", "d5", "d2", "d4"],  # d1 relevant, found at rank 1
        "q2": ["d3", "d1", "d5", "d2", "d4"],  # d2 relevant, found at rank 4
        "q3": ["d5", "d4", "d3", "d2", "d1"],  # d1 relevant, found at rank 5
    }
    relevant = {
        "q1": {"d1": 1.0},
        "q2": {"d2": 1.0},
        "q3": {"d1": 1.0},
    }

    metrics = compute_all_metrics(retrieved, relevant, k_values=[1, 5])
    for name, value in sorted(metrics.items()):
        print(f"  {name}: {value:.4f}")
