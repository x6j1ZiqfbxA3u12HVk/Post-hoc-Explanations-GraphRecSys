"""CPU-only unit tests for the human-readable Leave-One-Out explanation demo."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.demo_loo_explanation import (
    build_loo_explanation,
    extract_user_ratings,
    format_human_loo_explanation,
    select_demo_case,
)
from explanations.leave_one_out import evaluate_joint_removal, explain_recommendation
from models.lightgcn import Graph, LightGCN
from models.torch_lightgcn import TorchLightGCN


FORBIDDEN_JARGON = (
    "graph perturbation",
    "adjacency matrix",
    "low-rank",
    "embedding propagation",
    "counterfactual deletion",
)


def _build_small_cpu_fixture() -> tuple[Graph, LightGCN, pd.DataFrame, dict[int, str]]:
    rng = np.random.default_rng(7)
    n_users, n_items = 8, 20
    rows: list[tuple[int, int, int, int]] = []
    for u in range(n_users):
        chosen = sorted(int(i) for i in rng.choice(n_items, size=6, replace=False))
        for idx, item_id in enumerate(chosen):
            rating = ((u + idx) % 5) + 1
            rows.append((u, item_id, rating, 1_000_000 + idx))

    train_df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    graph = Graph.from_dataframe(train_df, n_users, n_items)
    model = TorchLightGCN(n_users, n_items, emb_dim=16, n_layers=3, seed=2020).to_numpy_model()
    titles = {i: f"Film Title {i:02d} (1995)" for i in range(n_items)}
    return graph, model, train_df, titles


def test_demo_maps_titles_ratings_and_matches_loo_ordering_and_joint_evaluator():
    graph, model, train_df, titles = _build_small_cpu_fixture()
    user = 0
    cand_mask = graph.candidate_mask(user)
    scores = model.scores(graph, user)
    target_item = int(model.top_k(scores, k=5, candidate_mask=cand_mask)[0])

    ratings = extract_user_ratings(train_df, user)
    m = 3
    top_k = 5

    record = build_loo_explanation(
        model,
        graph,
        user=user,
        target_item=target_item,
        movie_titles=titles,
        m=m,
        top_k=top_k,
        user_ratings=ratings,
    )
    rendered = format_human_loo_explanation(record)

    expected_loo = explain_recommendation(model, graph, user, target_item)
    expected_selected = [int(x) for x in expected_loo[:m]]
    expected_joint = evaluate_joint_removal(
        model,
        graph,
        user=user,
        target_item=target_item,
        ranked_items=expected_loo,
        sizes=(m,),
        top_k=top_k,
    )[m]
    direct_scores = model.scores_without_edges(graph, user, expected_selected)
    direct_new_rank = LightGCN.rank(direct_scores, target_item, cand_mask)

    assert record["loo_ordering"] == [int(x) for x in expected_loo]
    assert record["removed_items"] == expected_selected
    assert [int(entry["item_id"]) for entry in record["influential_items"]] == expected_selected
    assert record["original_rank"] == int(expected_joint["original_rank"])
    assert record["new_rank"] == int(expected_joint["new_rank"]) == direct_new_rank

    assert f"Recommended movie: {titles[target_item]}" in rendered
    assert f"Original ranking: #{record['original_rank']}" in rendered
    assert f"New rank: #{record['new_rank']}" in rendered
    for pos, item_id in enumerate(expected_selected, start=1):
        expected_line = f"{pos}. {titles[item_id]} (your rating: {ratings[item_id]}/5)"
        assert expected_line in rendered

    lower_text = rendered.lower()
    for term in FORBIDDEN_JARGON:
        assert term not in lower_text


def test_demo_output_distinguishes_leaving_vs_remaining_in_top_k():
    graph, model, _, titles = _build_small_cpu_fixture()

    # Construct an explicit pair of thresholds around an actual joint-removal rank transition.
    found_exit_case = False
    for user in range(graph.n_users):
        cand_mask = graph.candidate_mask(user)
        scores = model.scores(graph, user)
        ranked_candidates = model.top_k(scores, k=int(cand_mask.sum()), candidate_mask=cand_mask)
        for target_item in map(int, ranked_candidates):
            probe_record = build_loo_explanation(
                model,
                graph,
                user=user,
                target_item=target_item,
                movie_titles=titles,
                m=3,
                top_k=int(cand_mask.sum()),
            )
            orig_rank = int(probe_record["original_rank"])
            new_rank = int(probe_record["new_rank"])
            if new_rank > orig_rank:
                # With top_k = orig_rank, new_rank > top_k -> leaves Top-K.
                exited_record = build_loo_explanation(
                    model,
                    graph,
                    user=user,
                    target_item=target_item,
                    movie_titles=titles,
                    m=3,
                    top_k=orig_rank,
                )
                exited_text = format_human_loo_explanation(exited_record)
                assert exited_record["exited_top_k"] is True
                assert (
                    f"The movie is no longer among your Top-{orig_rank} recommendations."
                    in exited_text
                )
                assert (
                    f"The movie remains among your Top-{orig_rank} recommendations."
                    not in exited_text
                )

                # With top_k = new_rank, new_rank <= top_k -> remains inside Top-K.
                remained_record = build_loo_explanation(
                    model,
                    graph,
                    user=user,
                    target_item=target_item,
                    movie_titles=titles,
                    m=3,
                    top_k=new_rank,
                )
                remained_text = format_human_loo_explanation(remained_record)
                assert remained_record["exited_top_k"] is False
                assert (
                    f"The movie remains among your Top-{new_rank} recommendations."
                    in remained_text
                )
                assert (
                    f"The movie is no longer among your Top-{new_rank} recommendations."
                    not in remained_text
                )
                found_exit_case = True
                break
        if found_exit_case:
            break

    assert found_exit_case, "Expected at least one candidate item whose rank worsens after LOO deletion."


def test_select_demo_case_returns_valid_user_and_candidate_item():
    graph, model, train_df, titles = _build_small_cpu_fixture()
    user, target_item, cache = select_demo_case(
        model,
        graph,
        movie_titles=titles,
        m=2,
        top_k=5,
        n_users=4,
        targets_per_user=3,
        seed=2020,
    )
    assert 0 <= user < graph.n_users
    assert bool(graph.candidate_mask(user)[target_item])
    assert cache.user == user

    record = build_loo_explanation(
        model,
        graph,
        user=user,
        target_item=target_item,
        movie_titles=titles,
        m=2,
        top_k=5,
        user_ratings=extract_user_ratings(train_df, user),
        cache=cache,
    )
    assert 1 <= int(record["original_rank"]) <= 5

