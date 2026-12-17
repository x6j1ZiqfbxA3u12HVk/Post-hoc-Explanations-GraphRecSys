"""Recommendation accuracy and post-hoc explanation faithfulness metrics."""
from evaluation.metrics import (
    build_user_item_dict,
    compute_minimal_explanation_size,
    compute_removal_ceiling,
    dcg_at_k,
    evaluate_recommendations,
    idcg_at_k,
    ndcg_at_k,
    summarize_deletion_by_size,
    summarize_minimal_sizes,
)

__all__ = [
    "build_user_item_dict",
    "compute_minimal_explanation_size",
    "compute_removal_ceiling",
    "dcg_at_k",
    "evaluate_recommendations",
    "idcg_at_k",
    "ndcg_at_k",
    "summarize_deletion_by_size",
    "summarize_minimal_sizes",
]
