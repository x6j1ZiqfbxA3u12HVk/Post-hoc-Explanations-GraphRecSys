"""Exactness of the batched, GPU and low-rank deletion scorers.

Every backend must agree with the float64 reference `LightGCN.scores(graph.without_edges(u, S), u)`
(graph rebuild and re-propagation) on the trained MovieLens 100K checkpoint, for |S| in
{1, 2, 5, 10}, and must give the same candidate ranks.
"""
from __future__ import annotations

import numpy as np
import pytest

import config
from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache, UserDeltaEngine

CKPT = config.CHECKPOINTS_DIR / "lgn-ml-100k-3-64-ep500.pth.tar"  # main model of the paper


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.fixture(scope="module")
def ml100k():
    if not CKPT.exists():
        pytest.skip(f"trained checkpoint {CKPT} not available")
    from data.movielens100k import N_ITEMS, N_USERS, load_movielens_split

    train_df, _ = load_movielens_split(config.RAW_DATA_DIR, fold=1)
    graph = Graph.from_dataframe(train_df, N_USERS, N_ITEMS)
    model = LightGCN.from_checkpoint(CKPT, N_USERS, N_ITEMS, n_layers=3)
    return model, graph


def _random_cases(graph: Graph, n_users: int = 8, seed: int = 7):
    rng = np.random.default_rng(seed)
    users = [u for u in range(graph.n_users) if graph.user_degree(u) >= 12]
    picked = rng.choice(users, size=n_users, replace=False)
    cases = []
    for u in picked:
        hist = graph.user_items(int(u))
        subsets = [rng.choice(hist, size=s, replace=False).tolist() for s in (1, 2, 5, 10) for _ in range(2)]
        cases.append((int(u), subsets))
    return cases


def _assert_rank_agreement(scores_a, scores_b, cand_mask, tol_gap=1e-9):
    """Ranks of the reference Top-50 must agree exactly, except for genuine near-ties."""
    top = LightGCN.top_k(scores_b, 50, cand_mask)
    ra = LightGCN.ranks_for_items(scores_a, top, cand_mask)
    rb = LightGCN.ranks_for_items(scores_b, top, cand_mask)
    if np.array_equal(ra, rb):
        return
    cand = np.flatnonzero(cand_mask)
    for it, x, y in zip(top, ra, rb):
        if x != y:
            gaps = np.abs(scores_b[cand] - scores_b[it])
            gaps[cand == it] = np.inf
            assert gaps.min() < tol_gap, f"rank mismatch for item {it}: {x} vs {y} without a near-tie"


def test_lowrank_engine_matches_full_rebuild_multi_edge(ml100k):
    model, graph = ml100k
    lc = GraphLayerCache(model, graph)
    for user, subsets in _random_cases(graph):
        engine = UserDeltaEngine(model, graph, user, layer_cache=lc)
        out = engine.scores_batch(subsets)
        cand = graph.candidate_mask(user)
        for row, sub in zip(out, subsets):
            ref = model.scores(graph.without_edges(user, sub), user)
            np.testing.assert_allclose(row, ref, rtol=0, atol=1e-12)
            _assert_rank_agreement(row, ref, cand)


def test_lowrank_engine_edge_cases(ml100k):
    model, graph = ml100k
    lc = GraphLayerCache(model, graph)
    # (a) all of a user's edges (r = 0); (b) empty subset; (c) items outside N_u are ignored,
    # as in Graph.without_edges.
    user = int(np.argmin([graph.user_degree(u) for u in range(graph.n_users)]))
    hist = graph.user_items(user)
    non_hist = np.flatnonzero(graph.candidate_mask(user))[:3]
    engine = UserDeltaEngine(model, graph, user, layer_cache=lc)
    subsets = [hist.tolist(), [], non_hist.tolist() + [int(hist[0])]]
    out = engine.scores_batch(subsets)
    for row, sub in zip(out, subsets):
        ref = model.scores(graph.without_edges(user, sub), user)
        np.testing.assert_allclose(row, ref, rtol=0, atol=1e-12)


def test_lowrank_engine_degree_one_item():
    """Deleting the only edge of an item (new degree 0, so c_j = 0) on a toy graph."""
    rng = np.random.default_rng(0)
    rows = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3])
    cols = np.array([0, 1, 4, 1, 2, 2, 3, 0, 3])  # item 4 has only user 0
    graph = Graph(4, 5, rows, cols)
    model = LightGCN(rng.normal(size=(9, 6)), 4, 5, n_layers=3)
    engine = UserDeltaEngine(model, graph, 0)
    for sub in ([4], [4, 0], [0, 1, 4], [1]):
        np.testing.assert_allclose(
            engine.scores_batch([sub])[0], model.scores(graph.without_edges(0, sub), 0), atol=1e-12
        )


@pytest.mark.skipif(not _cuda(), reason="CUDA/ROCm GPU not available")
@pytest.mark.parametrize("gpu_dtype,atol", [("float64", 1e-10), ("float32", 5e-5)])
def test_gpu_batch_matches_cpu_multi_edge(ml100k, gpu_dtype, atol):
    """Several removed items in the same batch row of the dense GPU path."""
    model, graph = ml100k
    for user, subsets in _random_cases(graph, n_users=5, seed=11):
        out = model.scores_without_edges_batch(graph, user, subsets, use_gpu=True, gpu_dtype=gpu_dtype)
        cand = graph.candidate_mask(user)
        for row, sub in zip(out, subsets):
            ref = model.scores(graph.without_edges(user, sub), user)
            np.testing.assert_allclose(row, ref, rtol=0, atol=atol)
            if gpu_dtype == "float64":
                _assert_rank_agreement(row, ref, cand)


def test_cpu_batch_fallback_matches(ml100k):
    model, graph = ml100k
    user, subsets = _random_cases(graph, n_users=1, seed=3)[0]
    out = model.scores_without_edges_batch(graph, user, subsets, use_gpu=False)
    for row, sub in zip(out, subsets):
        np.testing.assert_allclose(row, model.scores(graph.without_edges(user, sub), user), atol=1e-12)


def test_gpu_cache_not_keyed_by_recycled_id(ml100k):
    """A new Graph object must not reuse device tensors cached for another graph."""
    if not _cuda():
        pytest.skip("CUDA/ROCm GPU not available")
    model, graph = ml100k
    user = 0
    hist = graph.user_items(user)
    g2 = graph.without_edges(5, graph.user_items(5)[:3])
    a = model.scores_without_edges_batch(graph, user, [[int(hist[0])]])[0]
    b = model.scores_without_edges_batch(g2, user, [[int(hist[0])]])[0]
    np.testing.assert_allclose(b, model.scores(g2.without_edges(user, [int(hist[0])]), user), atol=1e-10)
    assert not np.allclose(a, b)
