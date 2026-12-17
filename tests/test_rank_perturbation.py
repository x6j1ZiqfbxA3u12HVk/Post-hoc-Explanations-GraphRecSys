"""Fixed candidate-set ranking and Leave-One-Out tie-breaking."""
import numpy as np
import pytest

from explanations.leave_one_out import (
    UserPerturbationCache,
    evaluate_joint_removal,
    explain_recommendation,
    explain_recommendation_from_cache,
)
from models.lightgcn import Graph, LightGCN


def test_fixed_candidate_set_excludes_deleted_history_item():
    edges = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 0], [2, 1], [2, 3]])
    graph = Graph(3, 4, edges[:, 0], edges[:, 1])
    model = LightGCN(np.eye(7), 3, 4, n_layers=3)

    fixed_mask = graph.candidate_mask(0)
    assert list(np.flatnonzero(fixed_mask)) == [2, 3]

    # After removing (u0, i0), ranks are still counted over {i2, i3} only.
    res = evaluate_joint_removal(model, graph, user=0, target_item=3, ranked_items=[0, 1], sizes=[1, 2], top_k=1)
    assert res[1]["original_rank"] == 1
    assert res[1]["new_rank"] == 2
    assert res[1]["rank_drop"] == 1
    assert res[1]["exited_top_k"] is True

    with pytest.raises(ValueError, match="training history"):
        explain_recommendation(model, graph, user=0, target_item=0)


def test_rank_drop_ties_broken_by_score_decrease():
    """Items with equal rank drop are ordered by larger score decrease first."""
    cand_mask = np.array([True, True, True] + [False] * 28, dtype=bool)
    cache = UserPerturbationCache(
        user=0,
        history=np.array([10, 20, 30], dtype=np.int64),
        candidate_mask=cand_mask,
        candidate_ids=np.flatnonzero(cand_mask),
        # Candidates are items 0, 1, 2; target is item 0 (original score 0.90 -> rank 1)
        base_scores=np.array([0.90, 0.70, 0.50] + [0.0] * 28, dtype=np.float64),
        perturbed_scores=np.array(
            [
                # Removing item 10: target 0 drops to 0.85 (still rank 1 -> rank_drop=0, score_drop=0.05)
                [0.85, 0.70, 0.50] + [0.0] * 28,
                # Removing item 20: target 0 drops to 0.72 (still rank 1 -> rank_drop=0, score_drop=0.18)
                [0.72, 0.70, 0.50] + [0.0] * 28,
                # Removing item 30: target 0 drops to 0.60 (< 0.70 -> rank 2 -> rank_drop=1, score_drop=0.30)
                [0.60, 0.70, 0.50] + [0.0] * 28,
            ],
            dtype=np.float64,
        ),
    )

    ranked, details = explain_recommendation_from_cache(cache, target_item=0)
    # Item 30 has rank_drop 1; items 20 and 10 tie at 0, and 20 has the larger score drop.
    assert list(ranked) == [30, 20, 10]
    assert [d["rank_drop"] for d in details] == [1, 0, 0]
    assert details[1]["score_drop"] > details[2]["score_drop"]


def test_rank_and_top_k_agree_under_exact_score_ties():
    """`rank(i) <= K` must agree with `i in top_k(K)` under exact score ties."""
    scores = np.array([1.0, 1.0, 0.5, 1.0], dtype=np.float64)
    cand_mask = np.array([True, True, True, True], dtype=bool)
    for k in (1, 2, 3, 4):
        top_set = set(map(int, LightGCN.top_k(scores, k=k, candidate_mask=cand_mask)))
        by_rank = {i for i in range(4) if LightGCN.rank(scores, i, cand_mask) <= k}
        assert top_set == by_rank
    vec_ranks = LightGCN.ranks_for_items(scores, np.array([0, 1, 2, 3]), cand_mask)
    assert list(vec_ranks) == [LightGCN.rank(scores, i, cand_mask) for i in range(4)]
