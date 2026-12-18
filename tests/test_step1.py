"""Tests for the ablation switch and the statistics in `experiments.run_step1`."""
from __future__ import annotations

import numpy as np

from experiments.run_step1 import FULL, LOO, bootstrap_weights, mean_ci, summarise
from explanations import build_user_perturbation_cache, explain_counterfactual_search
from models.lightgcn import Graph, LightGCN


def _toy(seed: int):
    rng = np.random.default_rng(seed)
    n_users, n_items = 25, 40
    edges = [(u, int(i)) for u in range(n_users) for i in rng.choice(n_items, size=12, replace=False)]
    graph = Graph(n_users, n_items, np.array([e[0] for e in edges]), np.array([e[1] for e in edges]))
    model = LightGCN(rng.normal(size=(n_users + n_items, 8)), n_users, n_items, n_layers=3)
    return model, graph


def test_prune_switch_keeps_exit_and_never_gives_a_smaller_set():
    """Without pruning the target still exits, at a size no smaller than with pruning."""
    compared = 0
    for seed in range(4):
        model, graph = _toy(seed)
        for user in range(6):
            cache = build_user_perturbation_cache(model, graph, user)
            top = model.top_k(cache.base_scores, k=5, candidate_mask=cache.candidate_mask)
            for item in map(int, top):
                sizes = []
                for prune in (True, False):
                    order = explain_counterfactual_search(
                        model, graph, user, item, max_steps=8, top_k=5, cache=cache, swap_rounds=0, prune=prune
                    )
                    assert sorted(order.tolist()) == sorted(cache.history.tolist())
                    ranks = [
                        LightGCN.rank(cache.get_subset_scores(model, graph, order[:m]), item, cache.candidate_mask)
                        for m in range(1, 9)
                    ]
                    sizes.append(next((m for m, r in enumerate(ranks, 1) if r > 5), None))
                assert (sizes[0] is None) == (sizes[1] is None)
                if sizes[0] is not None:
                    assert sizes[0] <= sizes[1]
                    compared += 1
    assert compared > 0


def test_bootstrap_resamples_whole_users():
    users = np.array([3, 3, 3, 7, 7, 7])
    weights = bootstrap_weights(users, 500, seed=0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert np.all(weights[:, 0] == weights[:, 1]) and np.all(weights[:, 3] == weights[:, 5])
    ci = mean_ci(np.array([1.0, 1, 1, 0, 0, 0]), weights)
    assert ci["mean"] == 0.5 and ci["ci_low"] == 0.0 and ci["ci_high"] == 1.0


def test_summary_metrics_on_known_ranks():
    original = np.array([20, 20])
    full = np.array([[20, 21] + [22] * 8, [20] * 10])
    loo = np.array([[20] * 10, [20] * 10])
    overall, paired, by_rank = summarise({FULL: full, LOO: loo}, original, np.array([1, 2]), n_boot=200)
    assert overall[FULL]["exit@1"]["mean"] == 0.0 and overall[FULL]["exit@2"]["mean"] == 0.5
    assert overall[FULL]["m_star_penalised"]["mean"] == (2 + 11) / 2
    assert paired[LOO]["success"]["full_better"] == 1 and paired[LOO]["success"]["other_better"] == 0
    assert by_rank[20][FULL]["n_cases"] == 2
