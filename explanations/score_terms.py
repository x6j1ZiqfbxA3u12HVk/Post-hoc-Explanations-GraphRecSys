"""Score-term baseline: order N_u by the additive contribution c_{ui}(j) of Eq. 3.

On the full graph G, y_hat_{ui} = own_term + sum_{j in N_u} c_{ui}(j). The terms are exact
for G but do not account for degree renormalisation after an edge is removed.
"""
from __future__ import annotations

import numpy as np

from models.lightgcn import Graph, LightGCN


class ScoreTermsCache:
    """Layer embeddings and item degrees on G, reused across Eq. 3 evaluations."""

    def __init__(self, model: LightGCN, graph: Graph):
        self.model = model
        self.graph = graph
        self.layers = model.layer_embeddings(graph)
        combined = sum(self.layers) * model.alpha
        self.item_final = combined[model.n_users :]
        self.item_agg_prev = (
            sum(self.layers[l - 1][model.n_users :] for l in range(1, model.L + 1)) * model.alpha
        )
        self.item_degrees = graph.item_degrees()

    def own_term(self, user: int, target_item: int) -> float:
        e_i = self.item_final[int(target_item)]
        return float(self.model.alpha * (self.model.E0[int(user)] @ e_i))

    def contributions(self, user: int, target_item: int) -> tuple[np.ndarray, np.ndarray]:
        history = self.graph.user_items(user)
        if len(history) == 0:
            return history, np.empty(0, dtype=np.float64)
        deg_u = float(len(history))
        deg_j = self.item_degrees[history]
        e_i = self.item_final[int(target_item)]
        terms = (self.item_agg_prev[history] @ e_i) / np.sqrt(deg_u * deg_j)
        return history, terms


def explain_score_terms(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    cache: ScoreTermsCache | None = None,
) -> np.ndarray:
    """Order N_u by descending c_{ui}(j) on the full graph."""
    if cache is not None:
        history, terms = cache.contributions(user, target_item)
    else:
        _, history, terms = model.score_terms(graph, user, int(target_item))

    if len(history) == 0:
        return history

    order = np.lexsort((history, -terms))
    return history[order].astype(np.int64, copy=False)
