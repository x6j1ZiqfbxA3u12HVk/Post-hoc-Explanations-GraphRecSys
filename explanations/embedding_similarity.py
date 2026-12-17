"""Embedding-similarity baseline: order N_u by e_j^T e_i in the final embedding space."""
from __future__ import annotations

import numpy as np

from models.lightgcn import Graph, LightGCN


def explain_embedding_similarity(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    item_embeddings: np.ndarray | None = None,
    cosine: bool = False,
) -> np.ndarray:
    """Order N_u descending by e_j^T e_i (or cosine similarity if `cosine=True`)."""
    history = graph.user_items(user)
    if len(history) == 0:
        return history

    if item_embeddings is None:
        _, item_embeddings = model.final_embeddings(graph)

    e_i = item_embeddings[int(target_item)]
    e_past = item_embeddings[history]
    sims = e_past @ e_i

    if cosine:
        norm_i = max(float(np.linalg.norm(e_i)), 1e-12)
        norms_past = np.maximum(np.linalg.norm(e_past, axis=1), 1e-12)
        sims = sims / (norms_past * norm_i)

    order = np.lexsort((history, -sims))
    return history[order].astype(np.int64, copy=False)
