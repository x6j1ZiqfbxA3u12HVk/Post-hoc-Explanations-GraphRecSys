"""Tests for the full-history removal ceiling."""
import numpy as np

from evaluation.metrics import compute_removal_ceiling
from models.lightgcn import Graph, LightGCN


def test_removal_ceiling_on_toy_and_synthetic_graphs():
    # On the toy graph with E0 = I_7, removing all edges of u0 leaves e_u0 = alpha * e_u0^(0),
    # which is orthogonal to the candidates i2 and i3.
    edges = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 0], [2, 1], [2, 3]])
    toy_graph = Graph(3, 4, edges[:, 0], edges[:, 1])
    toy_model = LightGCN(np.eye(7), 3, 4, n_layers=3)

    empty_scores = toy_model.scores_without_edges(toy_graph, 0, [0, 1])
    assert np.allclose(empty_scores[[2, 3]], [0.0, 0.0])

    # Summary keys and bounds on a random graph.
    rng = np.random.default_rng(2020)
    n_users, n_items = 8, 30
    pairs = {(int(rng.integers(0, n_users)), int(rng.integers(0, n_items))) for _ in range(90)}
    e_arr = np.array(sorted(pairs), dtype=np.int64)
    graph = Graph(n_users, n_items, e_arr[:, 0], e_arr[:, 1])
    model = LightGCN(rng.normal(scale=0.1, size=(n_users + n_items, 16)), n_users, n_items, n_layers=3)

    summary = compute_removal_ceiling(model, graph, top_k=5)
    assert summary["n_users_evaluated"] == n_users
    assert 0.0 <= summary["all_top_k_ceiling_exit_rate"] <= 1.0
    assert -1.0 <= summary["mean_user_embedding_cosine_after_full_removal"] <= 1.0


if __name__ == "__main__":
    test_removal_ceiling_on_toy_and_synthetic_graphs()
    print("Removal ceiling tests passed.")
