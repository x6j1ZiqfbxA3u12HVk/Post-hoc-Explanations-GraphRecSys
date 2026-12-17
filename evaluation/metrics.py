"""Recommendation accuracy and deletion-test metrics.

Accuracy: Recall@K, Precision@K and NDCG@K under the all-ranking protocol, averaged over
users with a non-empty test set T_u.

Deletion test, per explanation size m and cutoff K:
  - Top-K exit rate: share of (u, i) pairs with r_{-S}(u, i) > K.
  - Rank deterioration: r_{-S}(u, i) - r_G(u, i).
  - Minimal explanation size m* <= M_max and failure rate (still in Top-K at M_max).
  - Removal ceiling: share of Top-K items that exit when all of N_u is removed.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np

from models.lightgcn import Graph, LightGCN


def build_user_item_dict(df) -> dict[int, set[int]]:
    """Group a ratings DataFrame into {user_id: set(item_ids)}."""
    mapping: dict[int, set[int]] = defaultdict(set)
    for u, i in zip(df["user_id"].to_numpy(), df["item_id"].to_numpy()):
        mapping[int(u)].add(int(i))
    return dict(mapping)


def dcg_at_k(hits: Sequence[int] | np.ndarray, k: int = 20) -> float:
    """DCG@K = sum_{p=1..K} h_p / log2(p + 1), with 1-based rank position p."""
    h = np.asarray(hits[:k], dtype=np.float64)
    if h.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, h.size + 2, dtype=np.float64))
    return float(np.sum(h / discounts))


def idcg_at_k(n_relevant: int, k: int = 20) -> float:
    """IDCG@K = sum_{p=1..min(K, |T_u|)} 1 / log2(p + 1)."""
    ideal_len = min(int(k), int(n_relevant))
    if ideal_len <= 0:
        return 0.0
    discounts = np.log2(np.arange(2, ideal_len + 2, dtype=np.float64))
    return float(np.sum(1.0 / discounts))


def ndcg_at_k(hits: Sequence[int] | np.ndarray, n_relevant: int, k: int = 20) -> float:
    """NDCG@K = DCG@K / IDCG@K."""
    ideal = idcg_at_k(n_relevant, k=k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(hits, k=k) / ideal


def evaluate_recommendations(
    model: LightGCN,
    train_graph: Graph,
    test_items_by_user: Mapping[int, set[int]],
    k: int = 20,
    user_chunk_size: int = 512,
) -> dict[str, float]:
    """Recall@K, Precision@K and NDCG@K under the all-ranking protocol.

    Users are scored in chunks of `user_chunk_size` so the full |U| x |I| score matrix
    is never materialised.
    """
    users_emb, items_emb = model.final_embeddings(train_graph)
    items_emb_t = items_emb.T

    eval_users = [u for u, t_set in sorted(test_items_by_user.items()) if t_set]
    if not eval_users:
        raise ValueError("No users with non-empty test items were provided for evaluation.")

    recalls: list[float] = []
    precisions: list[float] = []
    ndcgs: list[float] = []

    for start in range(0, len(eval_users), user_chunk_size):
        batch_users = eval_users[start : start + user_chunk_size]
        batch_scores = users_emb[batch_users] @ items_emb_t

        for row_idx, user in enumerate(batch_users):
            test_set = test_items_by_user[user]
            scores = batch_scores[row_idx]
            train_items = train_graph.user_items(user)
            scores[train_items] = -np.inf

            if k < len(scores):
                part = np.argpartition(-scores, kth=k - 1)[:k]
                top_items = part[np.argsort(-scores[part], kind="stable")]
            else:
                top_items = np.argsort(-scores, kind="stable")[:k]

            hits = np.array([1 if int(item) in test_set else 0 for item in top_items], dtype=np.int64)
            n_hits = int(hits.sum())
            recalls.append(n_hits / float(len(test_set)))
            precisions.append(n_hits / float(k))
            ndcgs.append(ndcg_at_k(hits, len(test_set), k=k))

    return {
        f"recall@{k}": float(np.mean(recalls)),
        f"precision@{k}": float(np.mean(precisions)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "n_eval_users": int(len(recalls)),
    }


def summarize_deletion_by_size(
    records: Iterable[Mapping[str, float | int | bool]],
    sizes: Sequence[int],
    k: int = 20,
) -> dict[int, dict[str, float]]:
    """Aggregate joint-deletion records by explanation size `m` at recommendation cutoff `K`."""
    grouped: dict[int, list[Mapping[str, float | int | bool]]] = {int(m): [] for m in sizes}
    for rec in records:
        m = int(rec["m"])
        if m in grouped:
            grouped[m].append(rec)

    summary: dict[int, dict[str, float]] = {}
    for m in sizes:
        rows = grouped[int(m)]
        if not rows:
            summary[int(m)] = {
                "top_k_exit_rate": 0.0,
                "mean_rank_drop": 0.0,
                "median_rank_drop": 0.0,
                "mean_score_drop": 0.0,
                "n_cases": 0,
            }
            continue

        new_ranks = np.array([int(r["new_rank"]) for r in rows], dtype=np.float64)
        rank_drops = np.array([int(r["rank_drop"]) for r in rows], dtype=np.float64)
        score_drops = np.array([float(r["score_drop"]) for r in rows], dtype=np.float64)
        exits = new_ranks > float(k)

        summary[int(m)] = {
            "top_k_exit_rate": float(np.mean(exits)),
            "mean_rank_drop": float(np.mean(rank_drops)),
            "median_rank_drop": float(np.median(rank_drops)),
            "mean_score_drop": float(np.mean(score_drops)),
            "n_cases": int(len(rows)),
        }
    return summary


def compute_minimal_explanation_size(
    new_ranks_by_m: Mapping[int, int],
    k: int = 20,
    max_m: int = 10,
) -> int | None:
    """Return smallest explanation size m <= max_m where r_{-S_m}(u, i) > K, or None if still in Top-K."""
    for m in sorted(new_ranks_by_m):
        if m <= max_m and int(new_ranks_by_m[m]) > k:
            return int(m)
    return None


def summarize_minimal_sizes(
    min_sizes: Sequence[int | None],
    max_m: int = 10,
) -> dict[str, float]:
    """Summarise minimal explanation size m* and failure rate for `m <= max_m`."""
    total = len(min_sizes)
    if total == 0:
        return {
            "exit_within_max_rate": 0.0,
            "failure_rate": 1.0,
            "mean_min_size_if_exited": float("nan"),
            "median_min_size_if_exited": float("nan"),
            "mean_min_size_penalized": float(max_m + 1),
            "n_cases": 0,
        }

    exited = np.array([m for m in min_sizes if m is not None], dtype=np.float64)
    penalized = np.array([m if m is not None else (max_m + 1) for m in min_sizes], dtype=np.float64)
    success_rate = float(len(exited) / total)

    return {
        "exit_within_max_rate": success_rate,
        "failure_rate": float(1.0 - success_rate),
        "mean_min_size_if_exited": float(np.mean(exited)) if len(exited) > 0 else float("nan"),
        "median_min_size_if_exited": float(np.median(exited)) if len(exited) > 0 else float("nan"),
        "mean_min_size_penalized": float(np.mean(penalized)),
        "n_cases": int(total),
    }


def compute_removal_ceiling(
    model: LightGCN,
    graph: Graph,
    users: Sequence[int] | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    """Share of Top-K items that exit when all of user u's edges are removed.

    Without retraining, removing N_u leaves u's final embedding equal to alpha_0 * e_u^(0)
    (the own term of Eq. 3). This is a reference point rather than a strict upper bound,
    since a partial deletion can in principle displace an item that full deletion does not.
    """
    users_emb, items_emb = model.final_embeddings(graph)
    target_users = list(range(graph.n_users)) if users is None else [int(u) for u in users]

    all_exits: list[int] = []
    top_half_exits: list[int] = []
    boundary_exits: list[int] = []
    cosines: list[float] = []

    half_k = max(1, top_k // 2)
    boundary_start = max(1, top_k - 5)

    for u in target_users:
        history = graph.user_items(u)
        if len(history) == 0:
            continue
        cand_mask = graph.candidate_mask(u)
        if int(np.sum(cand_mask)) < top_k:
            continue

        orig_scores = items_emb @ users_emb[u]
        top_items = model.top_k(orig_scores, k=top_k, candidate_mask=cand_mask)

        empty_u_graph = graph.without_edges(u, history)
        mod_u_emb, mod_i_emb = model.final_embeddings(empty_u_graph)
        mod_scores = mod_i_emb @ mod_u_emb[u]

        denom = max(float(np.linalg.norm(users_emb[u]) * np.linalg.norm(mod_u_emb[u])), 1e-12)
        cosines.append(float((users_emb[u] @ mod_u_emb[u]) / denom))

        new_ranks = model.ranks_for_items(mod_scores, top_items, cand_mask)
        for pos_1based, new_r in enumerate(new_ranks, start=1):
            exited = int(new_r > top_k)
            all_exits.append(exited)
            if pos_1based <= half_k:
                top_half_exits.append(exited)
            if pos_1based >= boundary_start:
                boundary_exits.append(exited)

    return {
        "all_top_k_ceiling_exit_rate": float(np.mean(all_exits)) if all_exits else 0.0,
        "ranks_1_to_half_k_exit_rate": float(np.mean(top_half_exits)) if top_half_exits else 0.0,
        "boundary_ranks_exit_rate": float(np.mean(boundary_exits)) if boundary_exits else 0.0,
        "mean_user_embedding_cosine_after_full_removal": float(np.mean(cosines)) if cosines else 0.0,
        "n_users_evaluated": int(len(cosines)),
    }
