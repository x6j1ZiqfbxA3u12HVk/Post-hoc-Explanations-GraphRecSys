"""End-to-end tests for the explanation methods on a small synthetic graph."""
import numpy as np

from evaluation.metrics import compute_minimal_explanation_size
from explanations import (
    CoSRecContext,
    GNNExplainerContext,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_cosrec,
    explain_counterfactual_search,
    explain_embedding_similarity,
    explain_gnn_explainer,
    explain_gradient_saliency,
    explain_random,
    explain_recommendation,
    explain_score_terms,
    format_explanation,
)
from models.lightgcn import Graph, LightGCN
from models.simgcl import TorchSimGCL
from models.torch_lightgcn import TorchLightGCN


def _build_synthetic_rec_fixture():
    rng = np.random.default_rng(42)
    n_users, n_items = 10, 25
    pairs = set()
    for u in range(n_users):
        chosen = rng.choice(n_items, size=6, replace=False)
        for item in chosen:
            pairs.add((u, int(item)))
    edges = np.array(sorted(pairs), dtype=np.int64)
    graph = Graph(n_users, n_items, edges[:, 0], edges[:, 1])
    torch_model = TorchLightGCN(n_users, n_items, emb_dim=16, n_layers=3, seed=2020)
    np_model = torch_model.to_numpy_model()
    return graph, torch_model, np_model


def test_all_six_methods_produce_valid_history_permutations():
    graph, torch_model, np_model = _build_synthetic_rec_fixture()
    user = 0
    history = set(map(int, graph.user_items(user)))
    cand_mask = graph.candidate_mask(user)
    scores = np_model.scores(graph, user)
    target_item = int(np_model.top_k(scores, k=5, candidate_mask=cand_mask)[0])

    cache = build_user_perturbation_cache(np_model, graph, user)
    orderings = {
        "leave_one_out": explain_recommendation(np_model, graph, user, target_item, cache=cache),
        "leave_one_out_beam_swap": explain_counterfactual_search(
            np_model, graph, user, target_item, max_steps=4, top_k=3, cache=cache.fork()
        ),
        "random": explain_random(graph, user, target_item, seed=2020),
        "embedding_similarity": explain_embedding_similarity(np_model, graph, user, target_item),
        "score_terms": explain_score_terms(np_model, graph, user, target_item),
        "cosrec": explain_cosrec(torch_model, graph, user, target_item, top_k=3, epochs=6),
        "gradient_saliency": explain_gradient_saliency(torch_model, graph, user, target_item),
        "gnn_explainer": explain_gnn_explainer(torch_model, graph, user, target_item, epochs=10),
    }

    for name, ordered in orderings.items():
        assert len(ordered) == len(history), f"{name} length mismatch"
        assert set(map(int, ordered)) == history, f"{name} items do not match N_u"

        joint = evaluate_joint_removal(
            np_model,
            graph,
            user=user,
            target_item=target_item,
            ranked_items=ordered,
            sizes=(1, 2, 3),
            top_k=3,
            cache=cache,
        )
        ranks_by_m = {m: int(rec["new_rank"]) for m, rec in joint.items()}
        min_m = compute_minimal_explanation_size(ranks_by_m, k=3, max_m=3)
        assert min_m is None or 1 <= min_m <= 3


def test_format_explanation_renders_titles_and_rank_status():
    titles = {0: "Toy Story (1995)", 49: "Star Wars (1977)", 180: "Return of the Jedi (1983)"}
    text = format_explanation(
        target_item=180,
        selected_items=[49, 0],
        movie_titles=titles,
        original_rank=4,
        new_rank=27,
        top_k=20,
    )
    assert '"Return of the Jedi (1983)"' in text
    assert '"Star Wars (1977)"' in text
    assert '"Toy Story (1995)"' in text
    assert "exits Top-20" in text


def test_simgcl_training_step_and_lightgcn_inference_compatibility():
    graph, _, _ = _build_synthetic_rec_fixture()
    from models.torch_lightgcn import build_torch_bipartite_csr
    import torch

    simgcl = TorchSimGCL(graph.n_users, graph.n_items, emb_dim=16, n_layers=2, seed=2020)
    csr_pair = build_torch_bipartite_csr(graph)
    users = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    neg = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    loss, mf, cl = simgcl.simgcl_loss(csr_pair, users, pos, neg)
    loss.backward()
    assert torch.isfinite(loss) and mf.item() > 0 and cl.item() > 0
    np_simgcl = simgcl.to_numpy_model()
    assert np_simgcl.all_scores(graph).shape == (graph.n_users, graph.n_items)

    # With eps = 0 the perturbed view equals the mean of the clean layers 1..L.
    simgcl_zero = TorchSimGCL(graph.n_users, graph.n_items, emb_dim=16, n_layers=3, eps=0.0, seed=2020)
    with torch.no_grad():
        u_pert, i_pert = simgcl_zero.propagate_perturbed(csr_pair)
    clean_layers = simgcl_zero.to_numpy_model().layer_embeddings(graph)
    expected = sum(clean_layers[1:]) / 3.0
    assert np.allclose(u_pert.numpy(), expected[: graph.n_users], atol=1e-6)
    assert np.allclose(i_pert.numpy(), expected[graph.n_users :], atol=1e-6)


def test_batched_cosrec_and_gnn_explainer_match_single_pair():
    graph, torch_model, np_model = _build_synthetic_rec_fixture()
    pairs = []
    triples = []
    for u in (0, 1, 2):
        scores = np_model.scores(graph, u)
        cand = graph.candidate_mask(u)
        top4 = LightGCN.top_k(scores, k=4, candidate_mask=cand)
        t_item, b_item = int(top4[0]), int(top4[3])
        pairs.append((u, t_item))
        triples.append((u, t_item, b_item))

    c_ctx = CoSRecContext(torch_model, graph)
    batched_cos = c_ctx.explain_batch(triples, epochs=6, batch_size=2)
    for (u, t_item, _), b_ord in zip(triples, batched_cos):
        s_ord = explain_cosrec(torch_model, graph, u, t_item, top_k=3, epochs=6, context=c_ctx)
        assert np.array_equal(b_ord, s_ord)

    g_ctx = GNNExplainerContext(torch_model, graph)
    batched_gnn = g_ctx.explain_batch(pairs, epochs=6, seed=2020, batch_size=2)
    for (u, t_item), b_ord in zip(pairs, batched_gnn):
        s_ord = explain_gnn_explainer(torch_model, graph, u, t_item, epochs=6, seed=2020, context=g_ctx)
        assert np.array_equal(b_ord, s_ord)


def test_dashboard_tracker_removes_upcoming_stages(tmp_path):
    from utils.runtime import LiveStatusTracker

    status_file = tmp_path / "status.json"
    tracker = LiveStatusTracker(
        upcoming_stages=[
            "Training LIGHTGCN (L=3, ep=1000, ml-100k)",
            "Compute Theoretical Full-History Removal Ceiling",
            "RQ1-RQ3 Main Benchmark (MovieLens 100K, K=20)",
            "Generate Publication Figures & Report",
        ],
        status_path=status_file,
    )
    tracker.pop_upcoming("Training LIGHTGCN (L=3, ep=1000, ml-100k)")
    assert "Training LIGHTGCN (L=3, ep=1000, ml-100k)" not in tracker.state["upcoming_stages"]
    tracker.start_stage("RQ1-RQ3 Main Benchmark (MovieLens 100K, K=20)", total=10)
    assert tracker.state["upcoming_stages"] == ["Generate Publication Figures & Report"]
    tracker.finish_all("Done")
    assert tracker.state["upcoming_stages"] == []
