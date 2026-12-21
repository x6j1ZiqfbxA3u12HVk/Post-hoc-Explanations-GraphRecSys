"""Tests for the Beam+Swap search, cache forking, the GPU BPR sampler and batched baselines."""
from __future__ import annotations

import numpy as np
import pytest

import config
from explanations.leave_one_out import (
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_counterfactual_search,
    explain_recommendation,
)
from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache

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
    return model, graph, GraphLayerCache(model, graph)


def _targets(model, graph, users, k=20):
    out = []
    for u in users:
        top = LightGCN.top_k(model.scores(graph, u), k, graph.candidate_mask(u))
        out.extend((u, int(top[i])) for i in (0, k // 2, k - 1))
    return out


def test_search_returns_permutation_and_minimal_core(ml100k):
    model, graph, lc = ml100k
    n_checked = 0
    for u, t in _targets(model, graph, [3, 41, 87, 254, 640]):
        cache = build_user_perturbation_cache(model, graph, u, layer_cache=lc)
        order = explain_counterfactual_search(model, graph, u, t, top_k=20, cache=cache.fork())
        hist = graph.user_items(u)
        assert sorted(order.tolist()) == sorted(hist.tolist())
        res = evaluate_joint_removal(model, graph, u, t, order, sizes=range(1, 11), top_k=20, cache=cache)
        exited = [m for m in range(1, 11) if res[m]["exited_top_k"]]
        if not exited:
            continue
        m_star = exited[0]
        core = [int(x) for x in order[:m_star]]
        # Verify the exit with a graph rebuild, independent of the low-rank engine.
        ref = model.scores(graph.without_edges(u, core), u)
        assert LightGCN.rank(ref, t, graph.candidate_mask(u)) > 20
        # 1-minimality: dropping any single item breaks the exit.
        if m_star > 1:
            for i in range(m_star):
                reduced = core[:i] + core[i + 1 :]
                s = cache.get_subset_scores(model, graph, reduced)
                assert LightGCN.rank(s, t, cache.candidate_mask) <= 20
        n_checked += 1
    assert n_checked > 0


def test_search_not_worse_than_standard_loo_on_sample(ml100k):
    """Beam+Swap search must match or beat standard Leave-One-Out minimal size on a fixed sample."""
    model, graph, lc = ml100k
    worse = better = 0
    for u, t in _targets(model, graph, [3, 41, 87, 254, 640, 700, 12]):
        cache = build_user_perturbation_cache(model, graph, u, layer_cache=lc)

        def m_star(order):
            res = evaluate_joint_removal(model, graph, u, t, order, sizes=range(1, 11), top_k=20, cache=cache)
            hits = [m for m in range(1, 11) if res[m]["exited_top_k"]]
            return hits[0] if hits else 11

        new = m_star(explain_counterfactual_search(model, graph, u, t, cache=cache.fork()))
        std = m_star(explain_recommendation(model, graph, u, t, cache=cache))
        worse += int(new > std)
        better += int(new < std)
    assert worse <= better


def test_fork_has_isolated_memo(ml100k):
    model, graph, lc = ml100k
    cache = build_user_perturbation_cache(model, graph, 7, layer_cache=lc)
    fork = cache.fork()
    hist = cache.history
    assert len(fork.subset_scores) == 1 + len(hist)  # base + singles only
    fork.get_subset_scores(model, graph, hist[:3])
    assert frozenset(int(x) for x in hist[:3]) not in cache.subset_scores
    assert fork.engine is cache.engine


def test_lazy_cache_matches_full_sweep(ml100k):
    model, graph, lc = ml100k
    u = 41
    full = build_user_perturbation_cache(model, graph, u, layer_cache=lc)
    lazy = build_user_perturbation_cache(model, graph, u, layer_cache=lc, sweep=False)
    assert lazy.perturbed_scores.shape[0] == 0
    sub = full.history[[0, 4, 9]]
    np.testing.assert_allclose(
        lazy.get_subset_scores(model, graph, sub), full.get_subset_scores(model, graph, sub), atol=1e-12
    )


def test_screened_search_uses_only_screened_items(ml100k):
    model, graph, lc = ml100k
    u, t = _targets(model, graph, [87])[0]
    cache = build_user_perturbation_cache(model, graph, u, layer_cache=lc, sweep=False)
    hist = cache.history
    screen = np.arange(len(hist), dtype=np.float64)  # prefer the largest item positions
    stats: dict[str, int] = {}
    order = explain_counterfactual_search(
        model, graph, u, t, cache=cache, screen_scores=screen, screen_top_p=15, stats=stats
    )
    allowed = set(hist[-15:].tolist())
    assert set(int(x) for x in order[:10]) <= allowed
    assert sorted(order.tolist()) == sorted(hist.tolist())
    assert cache.engine.n_precomputed <= 15


@pytest.mark.skipif(not _cuda(), reason="CUDA/ROCm GPU not available")
def test_gpu_bpr_sampler_validity_and_reproducibility(ml100k):
    import torch

    from training.train import _GPUBPRSampler

    _, graph, _ = ml100k
    dev = torch.device("cuda")
    s1 = _GPUBPRSampler(graph, dev, seed=2020)
    s2 = _GPUBPRSampler(graph, dev, seed=2020)
    u1, p1, n1 = (x.cpu().numpy() for x in s1.sample_epoch())
    u2, p2, n2 = (x.cpu().numpy() for x in s2.sample_epoch())
    np.testing.assert_array_equal(u1, u2)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(n1, n2)

    dense = graph.R.toarray()
    assert len(u1) == graph.num_edges
    assert np.all(dense[u1, p1] == 1.0), "sampled positive is not a training edge"
    assert np.all(dense[u1, n1] == 0.0), "sampled negative is a training edge"
    # Users are uniform over active users and positives uniform within N_u.
    counts = np.bincount(u1, minlength=graph.n_users)
    active = np.flatnonzero(graph.user_degrees() > 0)
    expected = len(u1) / len(active)
    chi2 = float(np.sum((counts[active] - expected) ** 2 / expected))
    dof = len(active) - 1
    assert chi2 < dof + 6 * np.sqrt(2 * dof)
    # Positive offsets cover a heavy user's history.
    heavy = int(np.argmax(graph.user_degrees()))
    many = []
    for _ in range(3):
        users_e, pos_e, _neg = s1.sample_epoch()
        many.append(pos_e[users_e == heavy].cpu().numpy())
    many = np.concatenate(many)
    assert set(many.tolist()) <= set(graph.user_items(heavy).tolist())
    assert len(np.unique(many)) > 0.5 * min(len(many), graph.user_degree(heavy))


def test_float32_offset_never_reaches_degree():
    """floor(rand * deg) with float32 rand in [0, 1) must stay < deg for every degree."""
    import torch

    r_max = torch.tensor(1.0 - 2.0**-24, dtype=torch.float32)
    degs = torch.arange(1, 200_000, dtype=torch.float32)
    off = (r_max * degs).to(torch.long)
    assert bool(torch.all(off < degs.to(torch.long)))


def _check_order_consistent(order, hist, values, descending, tol):
    pos = {int(j): i for i, j in enumerate(hist)}
    vals = np.asarray([values[pos[int(j)]] for j in order])
    diffs = np.diff(vals) if not descending else -np.diff(vals)
    assert np.all(diffs >= -tol), f"batched order disagrees with single-pair values (min diff {diffs.min()})"


def test_cosrec_batch_equals_single(ml100k):
    from explanations.cosrec import CoSRecContext

    model, graph, _ = ml100k
    ctx = CoSRecContext(model, graph)
    triples = []
    for u in (5, 77, 300):
        top = LightGCN.top_k(model.scores(graph, u), 21, graph.candidate_mask(u))
        triples.append((u, int(top[3]), int(top[20])))
    batch_orders = ctx.explain_batch(triples, epochs=6, batch_size=8)
    for (u, t, b), order in zip(triples, batch_orders):
        hist, ret = ctx.optimize_retention(u, t, boundary_item=b, epochs=6)
        _check_order_consistent(order, hist, ret, descending=False, tol=2e-4)


def test_gnn_explainer_batch_equals_single(ml100k):
    from explanations.gnn_explainer import GNNExplainerContext

    model, graph, _ = ml100k
    ctx = GNNExplainerContext(model, graph)
    pairs = []
    for u in (5, 77):
        top = LightGCN.top_k(model.scores(graph, u), 5, graph.candidate_mask(u))
        pairs.append((u, int(top[2])))
    batch_orders = ctx.explain_batch(pairs, epochs=5, seed=2020, batch_size=4)
    for (u, t), order in zip(pairs, batch_orders):
        hist, masks = ctx.learn_user_edge_masks(u, t, epochs=5, seed=2020)
        _check_order_consistent(order, hist, masks, descending=True, tol=2e-4)
