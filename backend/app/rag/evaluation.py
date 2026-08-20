"""Truthful retrieval diagnostics for the evidence shown to the user."""


def evaluate_retrieval(evidence: list[dict], k: int, relevance_threshold: float) -> dict:
    """Evaluate the chunks returned for a question using the configured threshold."""
    ranked = evidence[:k]
    confidences = [float(item.get("confidence", 0.0)) for item in ranked]
    labels = [item.get("relevant", item.get("is_relevant")) for item in ranked]
    has_labels = all(label is not None for label in labels) and bool(labels)
    relevance = [
        bool(label) if has_labels else confidence >= relevance_threshold
        for label, confidence in zip(labels, confidences)
    ]
    relevant_hits = sum(relevance)
    precision_at_k = relevant_hits / len(ranked) if ranked else 0.0
    recall_at_k = precision_at_k if ranked else 0.0
    f1_at_k = (
        2 * precision_at_k * recall_at_k / (precision_at_k + recall_at_k)
        if precision_at_k + recall_at_k
        else 0.0
    )
    first_relevant = next((index for index, is_relevant in enumerate(relevance, 1) if is_relevant), None)
    mrr = 1 / first_relevant if first_relevant else 0.0
    dcg = sum(is_relevant / (index ** 0.5) for index, is_relevant in enumerate(relevance, 1))
    ideal_hits = min(relevant_hits, len(ranked))
    idcg = sum(1 / (index ** 0.5) for index in range(1, ideal_hits + 1))
    ndcg_at_k = dcg / idcg if idcg else 0.0
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    top_confidence = confidences[0] if confidences else 0.0
    lowest_confidence = min(confidences) if confidences else 0.0

    return {
        "k": k,
        "precision_at_k": round(precision_at_k, 3),
        "recall_at_k": round(recall_at_k, 3),
        "f1_at_k": round(f1_at_k, 3),
        "mrr": round(mrr, 3),
        "ndcg_at_k": round(ndcg_at_k, 3),
        "top_confidence": round(top_confidence, 3),
        "mean_confidence": round(mean_confidence, 3),
        "lowest_confidence": round(lowest_confidence, 3),
        "confidence_spread": round(top_confidence - lowest_confidence, 3),
        "evaluated_chunks": len(ranked),
        "relevance_threshold": relevance_threshold,
        "ground_truth_available": has_labels,
        "metric_source": "labels" if has_labels else "confidence_threshold",
    }