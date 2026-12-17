"""Tests for bipartite graph construction, edge deletion, and degree recomputation."""
import numpy as np

from models.lightgcn import Graph, LightGCN


def test_single_and_joint_edge_deletion_recomputes_degrees():
    edges = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 0], [2, 1], [2, 3]])
    graph = Graph(3, 4, edges[:, 0], edges[:, 1])
    original_adj = graph.norm_adj()

    # Each undirected edge gives two symmetric entries in A~.
    assert original_adj.nnz == 14
    assert np.allclose(original_adj.toarray(), original_adj.toarray().T)

    # Removing (u0, i0) lowers the degrees of u0 and i0 from 2 to 1 and rescales (u0, i1).
    modified = graph.without_edges(0, [0])
    mod_adj = modified.norm_adj()
    assert mod_adj.nnz == 12
    assert np.isfinite(mod_adj.data).all()

    # Before deletion: weight(u0, i1) = 1 / sqrt(2 * 3). After deletion: 1 / sqrt(1 * 3).
    assert np.isclose(original_adj[0, 3 + 1], 1.0 / np.sqrt(2.0 * 3.0))
    assert np.isclose(mod_adj[0, 3 + 1], 1.0 / np.sqrt(1.0 * 3.0))

    # The original graph is unchanged.
    assert graph.norm_adj().nnz == 14
    assert list(graph.user_items(0)) == [0, 1]


def test_isolated_node_after_deletion_has_zero_entries():
    edges = np.array([[0, 0], [1, 1]])
    graph = Graph(2, 2, edges[:, 0], edges[:, 1])
    modified = graph.without_edges(0, [0])
    adj = modified.norm_adj()
    assert adj.nnz == 2
    assert np.isfinite(adj.data).all()
    assert adj[0, :].nnz == 0
    # Perturbing a user that already has degree 0 must not raise.
    r_pert = modified.perturbed_bipartite_norm(0, [0, 1])
    assert r_pert.shape == (2, 2)


def test_fast_perturbed_bipartite_norm_matches_explicit_graph_rebuild():
    rng = np.random.default_rng(123)
    n_users, n_items = 15, 30
    pairs = {(int(rng.integers(0, n_users)), int(rng.integers(0, n_items))) for _ in range(120)}
    edges = np.array(sorted(pairs), dtype=np.int64)
    graph = Graph(n_users, n_items, edges[:, 0], edges[:, 1])
    model = LightGCN(rng.normal(size=(n_users + n_items, 16)), n_users, n_items, n_layers=3)

    for u in range(5):
        hist = graph.user_items(u)
        if len(hist) >= 2:
            drop_single = [int(hist[0])]
            drop_multi = [int(x) for x in hist[: min(3, len(hist))]]
            for drop in (drop_single, drop_multi, list(map(int, hist))):
                explicit = model.scores(graph.without_edges(u, drop), u)
                fast = model.scores_without_edges(graph, u, drop)
                assert np.allclose(explicit, fast, atol=1e-14)

            batch_subsets = [[], drop_single, drop_multi, list(map(int, hist))]
            batched = model.scores_without_edges_batch(graph, u, batch_subsets, chunk_size=2, use_gpu=True)
            for idx_b, drop in enumerate(batch_subsets):
                ref = model.scores(graph.without_edges(u, drop), u)
                assert np.allclose(batched[idx_b], ref, atol=1e-6)
