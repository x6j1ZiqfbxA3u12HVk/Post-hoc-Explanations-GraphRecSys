"""Random ordering of N_u."""
from __future__ import annotations

import numpy as np

from models.lightgcn import Graph


def explain_random(
    graph: Graph,
    user: int,
    target_item: int = 0,
    seed: int = 2020,
) -> np.ndarray:
    """Uniform random permutation of N_u, seeded by (seed, user, target_item)."""
    history = graph.user_items(user)
    if len(history) <= 1:
        return history.copy()
    rng = np.random.default_rng([int(seed), int(user), int(target_item)])
    return rng.permutation(history).astype(np.int64, copy=False)
