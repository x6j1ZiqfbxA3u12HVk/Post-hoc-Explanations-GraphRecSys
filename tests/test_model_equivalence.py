"""PyTorch and NumPy LightGCN agree, and the ranking metrics match a worked example."""
from pathlib import Path
import tempfile

import numpy as np
import torch

from evaluation.metrics import dcg_at_k, evaluate_recommendations, idcg_at_k, ndcg_at_k
from models.lightgcn import Graph, LightGCN
from models.torch_lightgcn import TorchLightGCN, build_torch_norm_adj


def _sample_graph_and_models():
    rng = np.random.default_rng(2020)
    n_users, n_items = 12, 20
    pairs = set()
    while len(pairs) < 75:
        pairs.add((int(rng.integers(0, n_users)), int(rng.integers(0, n_items))))
    edges = np.array(sorted(pairs), dtype=np.int64)
    graph = Graph(n_users, n_items, edges[:, 0], edges[:, 1])
    torch_model = TorchLightGCN(n_users, n_items, emb_dim=16, n_layers=3, seed=2020)
    numpy_model = torch_model.to_numpy_model()
    return graph, torch_model, numpy_model


def test_sparse_and_weighted_propagation_match_numpy():
    graph, torch_model, numpy_model = _sample_graph_and_models()
    norm_adj = build_torch_norm_adj(graph, dtype=torch.float32)

    with torch.no_grad():
        t_u, t_i = torch_model.propagate(norm_adj)
        coo = graph.R.tocoo()
        w = torch.ones(len(coo.row), dtype=torch.float32)
        w_u, w_i = torch_model.propagate_weighted_edges(
            torch.from_numpy(coo.row).long(),
            torch.from_numpy(coo.col).long(),
            w,
            recompute_degrees=True,
        )

    n_u, n_i = numpy_model.final_embeddings(graph)
    assert np.max(np.abs(t_u.numpy() - n_u)) < 1e-6
    assert np.max(np.abs(t_i.numpy() - n_i)) < 1e-6
    assert np.max(np.abs(w_u.numpy() - n_u)) < 1e-6
    assert np.max(np.abs(w_i.numpy() - n_i)) < 1e-6


def test_checkpoint_roundtrip_preserves_scores():
    graph, torch_model, numpy_model = _sample_graph_and_models()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "lgn.pth.tar"
        torch_model.save_checkpoint(ckpt)
        loaded_np = LightGCN.from_checkpoint(ckpt, graph.n_users, graph.n_items, n_layers=3)
        loaded_torch = TorchLightGCN.from_checkpoint(
            ckpt, graph.n_users, graph.n_items, emb_dim=16, n_layers=3
        )

    assert np.allclose(numpy_model.all_scores(graph), loaded_np.all_scores(graph), atol=1e-7)
    assert np.allclose(
        numpy_model.all_scores(graph),
        loaded_torch.to_numpy_model().all_scores(graph),
        atol=1e-7,
    )


def test_ndcg_worked_example():
    """32 test items with 6 hits in the top 20."""
    hits_top = [1] * 6 + [0] * 14
    hits_bottom = [0] * 14 + [1] * 6

    assert round(6 / 32, 2) == 0.19
    assert round(dcg_at_k(hits_top, k=20), 2) == 3.30
    assert round(dcg_at_k(hits_bottom, k=20), 2) == 1.43
    assert round(idcg_at_k(32, k=20), 2) == 7.04
    assert round(ndcg_at_k(hits_top, 32, k=20), 2) == 0.47
    assert round(ndcg_at_k(hits_bottom, 32, k=20), 2) == 0.20


def test_evaluate_recommendations_masks_training_items():
    edges = np.array([[0, 0], [0, 1], [1, 1], [1, 2], [2, 0], [2, 1], [2, 3]])
    graph = Graph(3, 4, edges[:, 0], edges[:, 1])
    model = LightGCN(np.eye(7), 3, 4, n_layers=3)
    metrics = evaluate_recommendations(model, graph, {0: {3}}, k=1)
    assert metrics["recall@1"] == 1.0
    assert metrics["ndcg@1"] == 1.0
    assert metrics["n_eval_users"] == 1
