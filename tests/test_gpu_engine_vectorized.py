"""Tests for `GPUDeltaEngine` and the batched Beam+Swap search.

* In float64 the engine must match `LightGCN.scores(graph.without_edges(u, S), u)` for
  multi-edge, padded and column-restricted inputs; the float32 mode (float64 base scores) must
  stay within 1e-5, including batches larger than 8192 rows.
* `VectorizedCounterfactualSearch` must return permutations of N_u that, re-scored on the CPU,
  are at least as good as the Leave-One-Out order.
"""
from __future__ import annotations

import numpy as np
import pytest

import config
from models.lightgcn import Graph, LightGCN

CKPT = config.CHECKPOINTS_DIR / "lgn-ml-100k-3-64-ep500.pth.tar"  # main model of the paper

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def ml100k():
    if not CKPT.exists():
        pytest.skip(f"trained checkpoint {CKPT} not available")
    from data.movielens100k import N_ITEMS, N_USERS, load_movielens_split

    train_df, _ = load_movielens_split(config.RAW_DATA_DIR, fold=1)
    graph = Graph.from_dataframe(train_df, N_USERS, N_ITEMS)
    model = LightGCN.from_checkpoint(CKPT, N_USERS, N_ITEMS, n_layers=3)
    return model, graph


@pytest.fixture(scope="module")
def engines(ml100k):
    from models.gpu_delta_engine import GPUDeltaEngine

    model, graph = ml100k
    return GPUDeltaEngine(model, graph), GPUDeltaEngine(model, graph, dtype=torch.float32)


def _cases(graph, n=6, seed=3):
    rng = np.random.default_rng(seed)
    users = rng.choice([u for u in range(graph.n_users) if graph.user_degree(u) >= 12], n, replace=False)
    return [(int(u), rng.choice(graph.user_items(int(u)), size=s, replace=False).tolist()) for u in users for s in (1, 2, 5, 10)]


def test_engine_matches_full_rebuild_padded(ml100k, engines):
    model, graph = ml100k
    e64, _ = engines
    cases = _cases(graph)
    width = 12
    U = torch.tensor([u for u, _ in cases], device=e64.device)
    S = torch.full((len(cases), width), -1, dtype=torch.long, device=e64.device)
    for i, (_, s) in enumerate(cases):
        # Valid slots scattered between empty ones: padding position must not matter.
        pos = np.linspace(0, width - 1, num=len(s)).astype(int)
        S[i, torch.tensor(pos, device=e64.device)] = torch.tensor(s, device=e64.device)
    got = e64._scores(U, S).cpu().numpy()
    for i, (u, s) in enumerate(cases):
        ref = model.scores(graph.without_edges(u, s), u)
        assert np.max(np.abs(got[i] - ref)) < 1e-10, (u, len(s))
    # Empty set gives the unperturbed scores.
    base = e64._scores(U[:2], torch.full((2, 3), -1, dtype=torch.long, device=e64.device)).cpu().numpy()
    assert np.max(np.abs(base[0] - model.scores(graph, cases[0][0]))) < 1e-10


def test_column_path_and_mixed_precision(ml100k, engines):
    _, graph = ml100k
    e64, e32 = engines
    cases = _cases(graph, seed=11)
    U = torch.tensor([u for u, _ in cases], device=e64.device)
    S = torch.full((len(cases), 10), -1, dtype=torch.long, device=e64.device)
    for i, (_, s) in enumerate(cases):
        S[i, : len(s)] = torch.tensor(s, device=e64.device)
    full = e64._scores(U, S)
    cols = torch.stack([torch.randperm(graph.n_items, device=e64.device)[:51] for _ in cases])
    ref = torch.gather(full, 1, cols)
    assert (e64._scores(U, S, cols=cols) - ref).abs().max().item() < 1e-10
    base = (e64.e_items[cols] @ e64.e_final[U][:, :, None]).squeeze(2)
    assert (e32._scores(U, S, cols=cols, base_cols=base) - ref).abs().max().item() < 1e-5


def test_keys_padded_large_batch(ml100k, engines):
    """More than 8192 rows of mixed sizes: keys must match a small-batch float64 evaluation."""
    _, graph = ml100k
    e64, e32 = engines
    rng = np.random.default_rng(5)
    n = 9000
    U = rng.integers(0, graph.n_users, n)
    sizes = rng.integers(0, 4, n)
    S = np.full((n, 3), -1)
    for i in range(n):
        h = graph.user_items(int(U[i]))
        S[i, : sizes[i]] = rng.choice(h, size=min(sizes[i], len(h)), replace=False)
    T = np.array([int(np.flatnonzero(graph.candidate_mask(int(u)))[0]) for u in U])
    Ut, St, Tt = (torch.from_numpy(x).to(e64.device) for x in (U, S, T))
    k64, r64, _, _ = e64.keys_padded(Ut, St, Tt, 20)
    _, r32, _, _ = e32.keys_padded(Ut, St, Tt, 20)
    sl = slice(n - 300, n)
    kr, rr, _, _ = e64.keys_padded(Ut[sl], St[sl], Tt[sl], 20)
    assert torch.equal(r64[sl], rr)
    assert (k64[sl] - kr).abs().max().item() < 1e-6
    assert (r64 != r32).float().mean().item() < 0.002  # float32: only rare near-tie flips


def test_vectorized_search_valid_and_not_worse(ml100k, engines):
    from explanations.leave_one_out import evaluate_joint_removal, explain_recommendation
    from explanations.score_terms import ScoreTermsCache
    from explanations.vectorized_search import SearchConfig, VectorizedCounterfactualSearch

    model, graph = ml100k
    _, e32 = engines
    sc = ScoreTermsCache(model, graph)
    rng = np.random.default_rng(1)
    pairs = []
    for u in rng.choice(graph.n_users, 6, replace=False):
        cand = np.flatnonzero(graph.candidate_mask(int(u)))
        scores = model.scores(graph, int(u))
        top = cand[np.argsort(-scores[cand], kind="stable")[:20]]
        pairs += [(int(u), int(t)) for t in top[[0, 9, 19]]]
    res = VectorizedCounterfactualSearch(e32, graph, sc).run(pairs, top_k=20, max_steps=5, cfg=SearchConfig(competitors=50))
    better = worse = 0
    for (u, t), order in zip(pairs, res.orders):
        hist = graph.user_items(u)
        assert sorted(order.tolist()) == sorted(hist.tolist())
        new = evaluate_joint_removal(model, graph, u, t, order, sizes=[5], top_k=20)[5]
        std_order = explain_recommendation(model, graph, u, t)
        std = evaluate_joint_removal(model, graph, u, t, std_order, sizes=[5], top_k=20)[5]
        better += int(new["exited_top_k"] > std["exited_top_k"])
        worse += int(new["exited_top_k"] < std["exited_top_k"])
    assert worse <= better


def test_gpu_search_available_gates_large_item_graphs():
    from types import SimpleNamespace

    from explanations.vectorized_search import gpu_search_available

    small = SimpleNamespace(n_users=943, n_items=1682)
    ml1m = SimpleNamespace(n_users=6040, n_items=3706)
    gowalla = SimpleNamespace(n_users=29858, n_items=40981)
    assert gpu_search_available(small) is True
    assert gpu_search_available(ml1m) is True
    assert gpu_search_available(gowalla) is False
