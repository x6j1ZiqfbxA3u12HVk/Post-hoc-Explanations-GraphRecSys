"""Benchmark driver.

1. Main comparison on MovieLens 100K (LightGCN, L=3, d=64, K=20) of Leave-One-Out,
   Leave-One-Out (Beam+Swap), CoSRec, Score Terms (Eq. 3), GNNExplainer, Embedding Similarity
   and Random, reporting Top-K exit rate, mean rank deterioration, minimal explanation size m*
   with failure rate at m = 10, and time per explanation.
2. Sensitivity to the list length K in {1, 10, 20, 50}.
3. Full-history removal ceiling and Eq. 3 score-term diagnostics.
4. SimGCL as a second recommender.
5. Propagation depth sweep L in {1, 2, 3, 4}.
6. A small check of frozen-embedding deletion against full retraining.
7. Optional Gowalla (--include-gowalla) and MovieLens 1M (--include-ml1m) runs.

Usage: python -m experiments.run_experiment [--include-gowalla] [--include-ml1m]
"""
from __future__ import annotations

import os

_DEFAULT_THREADS = str(os.cpu_count() or 8)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _DEFAULT_THREADS)

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np

import config
from data.movielens100k import N_ITEMS, N_USERS, load_movie_titles, load_movielens_split
from evaluation.metrics import (
    build_user_item_dict,
    compute_minimal_explanation_size,
    compute_removal_ceiling,
    evaluate_recommendations,
    summarize_deletion_by_size,
    summarize_minimal_sizes,
)
from explanations import (
    CoSRecContext,
    GNNExplainerContext,
    ScoreTermsCache,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_counterfactual_search,
    explain_embedding_similarity,
    explain_random,
    explain_recommendation,
    explain_recommendation_from_cache,
    format_explanation,
)
from explanations.vectorized_search import (
    FULL_CONFIG,
    GPUSearchRunner,
    gpu_search_available,
)
from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache
from models.torch_lightgcn import TorchLightGCN
from training.train import default_checkpoint_path, load_dataset_graph, train_lightgcn
from utils.runtime import LiveStatusTracker, configure_compute_runtime


BEAM_SWAP_LOO = "Leave-One-Out (Beam+Swap)"
STANDARD_LOO = "Leave-One-Out"

CORE_AND_OPTIONAL_METHODS = (
    BEAM_SWAP_LOO,
    STANDARD_LOO,
    "CoSRec",
    "Score Terms (Eq. 3)",
    "GNNExplainer",
    "Embedding Similarity",
    "Random",
)


def load_or_train_recommender(
    train_graph: Graph,
    test_items: Mapping[int, set[int]],
    dataset: str = "ml-100k",
    model_type: str = "lightgcn",
    n_layers: int = config.N_LAYERS,
    emb_dim: int = config.EMB_DIM,
    epochs: int = config.EPOCHS,
    fold: int = config.DEFAULT_FOLD,
    retrain: bool = False,
    tracker: LiveStatusTracker | None = None,
) -> tuple[TorchLightGCN, LightGCN, dict[str, float]]:
    """Load a cached checkpoint, or train LightGCN / SimGCL and save one."""
    ckpt = default_checkpoint_path(
        n_layers=n_layers,
        emb_dim=emb_dim,
        dataset=dataset,
        model_type=model_type,
        fold=fold,
        epochs=epochs,
    )
    label = f"{model_type.upper()} (L={n_layers}, ep={epochs}, {dataset})"
    if ckpt.exists() and not retrain:
        print(f"[backbone] loading cached {label} checkpoint from {ckpt}", flush=True)
        if tracker is not None:
            tracker.pop_upcoming(f"Training {label}")
        torch_model = TorchLightGCN.from_checkpoint(
            ckpt,
            n_users=train_graph.n_users,
            n_items=train_graph.n_items,
            emb_dim=emb_dim,
            n_layers=n_layers,
        )
        np_model = torch_model.to_numpy_model()
    else:
        if tracker is not None:
            tracker.start_stage(f"Training {label}", total=epochs, unit="epochs")
        torch_model, np_model, _ = train_lightgcn(
            train_graph=train_graph,
            test_items_by_user=test_items,
            model_type=model_type,
            n_layers=n_layers,
            emb_dim=emb_dim,
            epochs=epochs,
            seed=config.SEED,
            checkpoint_path=ckpt,
            verbose=True,
            tracker=tracker,
        )
        if tracker is not None:
            tracker.complete_stage(f"Trained {label}")

    rec_metrics = evaluate_recommendations(np_model, train_graph, test_items, k=config.TOP_K)
    print(
        f"[backbone {label}] Recall@{config.TOP_K}={rec_metrics[f'recall@{config.TOP_K}']:.4f} | "
        f"Precision@{config.TOP_K}={rec_metrics[f'precision@{config.TOP_K}']:.4f} | "
        f"NDCG@{config.TOP_K}={rec_metrics[f'ndcg@{config.TOP_K}']:.4f} "
        f"(over {rec_metrics['n_eval_users']} test users)",
        flush=True,
    )
    return torch_model, np_model, rec_metrics


def select_evaluation_users_and_targets(
    model: LightGCN,
    graph: Graph,
    n_users: int,
    targets_per_user: int,
    top_k: int = config.TOP_K,
    min_history: int = config.MAX_EXPLANATION_SIZE,
    seed: int = config.SEED,
) -> list[tuple[int, list[int]]]:
    """Sample users with |N_u| >= min_history and evenly spaced targets from their Top-K lists."""
    eligible = [
        u
        for u in range(graph.n_users)
        if graph.user_degree(u) >= min_history and (graph.n_items - graph.user_degree(u)) >= top_k
    ]
    rng = np.random.default_rng(seed)
    chosen_users = sorted(
        int(u) for u in rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    )

    users_emb, items_emb = model.final_embeddings(graph)
    workload: list[tuple[int, list[int]]] = []
    for u in chosen_users:
        cand_mask = graph.candidate_mask(u)
        u_scores = items_emb @ users_emb[u]
        top_items = model.top_k(u_scores, k=top_k, candidate_mask=cand_mask)
        if targets_per_user >= len(top_items):
            selected_targets = [int(i) for i in top_items]
        elif top_k == 1:
            selected_targets = [int(top_items[0])]
        else:
            idx = np.linspace(0, len(top_items) - 1, num=targets_per_user, dtype=int)
            selected_targets = [int(top_items[k]) for k in idx]
        workload.append((u, selected_targets))
    return workload


def evaluate_all_methods(
    torch_model: TorchLightGCN,
    np_model: LightGCN,
    graph: Graph,
    workload: Sequence[tuple[int, Sequence[int]]],
    sizes: Sequence[int] = config.ALL_EXPLANATION_SIZES,
    top_k: int = config.TOP_K,
    max_m: int = config.MAX_EXPLANATION_SIZE,
    cosrec_epochs: int = 12,
    gnn_epochs: int = 25,
    include_gnn_explainer: bool = True,
    include_beam_swap: bool = True,
    tracker: LiveStatusTracker | None = None,
    stage_label: str = "Evaluating explanation methods",
    case_rows: list[dict[str, object]] | None = None,
) -> tuple[dict[str, dict[str, object]], dict[str, float], dict[str, object], list[dict[str, object]]]:
    """Run every method on the same (user, target) pairs and summarise the deletion test.

    If ``case_rows`` is given, one row per (recommendation, method, m) is appended to it.
    """
    can_gpu_search = bool(include_beam_swap and gpu_search_available(graph))
    run_cpu_search = bool(include_beam_swap and not can_gpu_search)
    active_methods = [
        m
        for m in CORE_AND_OPTIONAL_METHODS
        if (include_gnn_explainer or m != "GNNExplainer")
        and (include_beam_swap or m != BEAM_SWAP_LOO)
    ]
    loo_cache_users = [STANDARD_LOO] + ([BEAM_SWAP_LOO] if run_cpu_search else [])

    records_by_method: dict[str, list[dict[str, object]]] = {m: [] for m in active_methods}
    min_sizes_by_method: dict[str, list[int | None]] = {m: [] for m in active_methods}
    elapsed_sec_by_method: dict[str, float] = {m: 0.0 for m in active_methods}
    setup_sec_by_method: dict[str, float] = {}

    t_emb0 = time.perf_counter()
    users_emb_all, item_embeddings = np_model.final_embeddings(graph)
    emb_setup_sec = time.perf_counter() - t_emb0

    t_sc0 = time.perf_counter()
    score_cache = ScoreTermsCache(np_model, graph)
    sc_setup_sec = time.perf_counter() - t_sc0

    # Per-graph layer cache for the low-rank deletion engine, shared by all users; its setup
    # time is charged to each leave-one-out method that uses it.
    t_lc0 = time.perf_counter()
    layer_cache = GraphLayerCache(np_model, graph)
    lc_setup_sec = time.perf_counter() - t_lc0

    cosrec_ctx = CoSRecContext(torch_model, graph)
    gnn_ctx = GNNExplainerContext(torch_model, graph) if include_gnn_explainer else None

    # Collect all (user, target, boundary item) triples so CoSRec and GNNExplainer can run
    # in batches before the per-pair loop.
    flat_pairs: list[tuple[int, int]] = []
    cosrec_triples: list[tuple[int, int, int | None]] = []
    base_scores_by_user: dict[int, np.ndarray] = {}

    for u_val, t_items in workload:
        if not t_items:
            continue
        u_int = int(u_val)
        u_scores = item_embeddings @ users_emb_all[u_int]
        base_scores_by_user[u_int] = u_scores
        cand_m = graph.candidate_mask(u_int)
        top_kp1 = LightGCN.top_k(u_scores, k=top_k + 1, candidate_mask=cand_m)
        b_item: int | None = (
            int(top_kp1[top_k])
            if len(top_kp1) > top_k
            else (int(top_kp1[-1]) if len(top_kp1) > 1 else None)
        )
        for t_item in t_items:
            t_int = int(t_item)
            flat_pairs.append((u_int, t_int))
            cosrec_triples.append((u_int, t_int, b_item))

    total_expected_pairs = len(flat_pairs)
    if tracker is not None:
        tracker.start_stage(stage_label, total=max(total_expected_pairs, 1), unit="explanations")

    if total_expected_pairs > 0:
        elapsed_sec_by_method["Embedding Similarity"] += emb_setup_sec
        elapsed_sec_by_method["Score Terms (Eq. 3)"] += sc_setup_sec
        for m_name in loo_cache_users:
            elapsed_sec_by_method[m_name] += lc_setup_sec

    ts_cos = time.perf_counter()
    cosrec_batch_orders = cosrec_ctx.explain_batch(cosrec_triples, epochs=cosrec_epochs, batch_size=64)
    elapsed_sec_by_method["CoSRec"] += time.perf_counter() - ts_cos
    cosrec_map: dict[tuple[int, int], np.ndarray] = {
        pair: order for pair, order in zip(flat_pairs, cosrec_batch_orders)
    }

    gnn_map: dict[tuple[int, int], np.ndarray] = {}
    if include_gnn_explainer and gnn_ctx is not None:
        ts_gnn = time.perf_counter()
        gnn_batch_orders = gnn_ctx.explain_batch(
            flat_pairs, epochs=gnn_epochs, seed=config.SEED, batch_size=64
        )
        elapsed_sec_by_method["GNNExplainer"] += time.perf_counter() - ts_gnn
        gnn_map = {pair: order for pair, order in zip(flat_pairs, gnn_batch_orders)}

    gpu_orders_map: dict[tuple[int, int], np.ndarray] = {}
    if can_gpu_search and flat_pairs:
        runner = GPUSearchRunner(np_model, graph, score_cache)
        res = runner.explain(flat_pairs, top_k=top_k, max_steps=max_m, cfg=FULL_CONFIG)
        elapsed_sec_by_method[BEAM_SWAP_LOO] += res.seconds["total"]
        setup_sec_by_method[BEAM_SWAP_LOO] = runner.setup_sec
        gpu_orders_map = dict(zip(flat_pairs, res.orders))
        del runner

    decomp_exact_errors: list[float] = []
    sub_vs_del_gaps: list[float] = []
    score_down_rank_worsened = 0
    score_down_rank_unchanged = 0
    score_down_rank_improved = 0
    total_score_down_edges = 0
    # Same counts split by the target's original rank: [unchanged, improved, worsened, total].
    score_down_by_rank: dict[int, list[int]] = {}
    top1_eq3_disagrees_with_loo = 0
    top1_matches_by_baseline: dict[str, int] = {
        m: 0
        for m in active_methods
        if m not in (STANDARD_LOO, BEAM_SWAP_LOO)
    }
    total_pairs = 0
    case_bank: list[dict[str, object]] = []

    t0 = time.perf_counter()
    for user_idx, (user, target_items) in enumerate(workload, start=1):
        if not target_items:
            continue

        # The single-edge sweep is shared by all targets of this user.
        t_cache0 = time.perf_counter()
        u_cache = build_user_perturbation_cache(
            np_model,
            graph,
            user,
            base_scores=base_scores_by_user.get(int(user)),
            layer_cache=layer_cache,
        )
        u_cache_sec = time.perf_counter() - t_cache0
        for m_name in loo_cache_users:
            elapsed_sec_by_method[m_name] += u_cache_sec

        for target_item in target_items:
            total_pairs += 1
            pair_key = (int(user), int(target_item))
            orderings: dict[str, np.ndarray] = {}

            ts = time.perf_counter()
            loo_order, loo_details = explain_recommendation_from_cache(u_cache, target_item)
            elapsed_sec_by_method[STANDARD_LOO] += time.perf_counter() - ts
            orderings[STANDARD_LOO] = loo_order

            ts = time.perf_counter()
            _, eq3_terms = score_cache.contributions(user, target_item)
            eq3_order = u_cache.history[np.lexsort((u_cache.history, -eq3_terms))].astype(
                np.int64, copy=False
            )
            eq3_sec = time.perf_counter() - ts
            elapsed_sec_by_method["Score Terms (Eq. 3)"] += eq3_sec
            orderings["Score Terms (Eq. 3)"] = eq3_order

            if run_cpu_search:
                ts = time.perf_counter()
                search_order = explain_counterfactual_search(
                    np_model,
                    graph,
                    user,
                    target_item,
                    max_steps=max_m,
                    top_k=top_k,
                    cache=u_cache.fork(),
                    eq3_order=eq3_order,
                )
                elapsed_sec_by_method[BEAM_SWAP_LOO] += time.perf_counter() - ts + eq3_sec
                orderings[BEAM_SWAP_LOO] = search_order
            elif can_gpu_search:
                orderings[BEAM_SWAP_LOO] = gpu_orders_map[pair_key]

            orderings["CoSRec"] = cosrec_map[pair_key]

            ts = time.perf_counter()
            sim_order = explain_embedding_similarity(
                np_model, graph, user, target_item, item_embeddings=item_embeddings
            )
            elapsed_sec_by_method["Embedding Similarity"] += time.perf_counter() - ts
            orderings["Embedding Similarity"] = sim_order

            ts = time.perf_counter()
            rand_order = explain_random(graph, user, target_item, seed=config.SEED)
            elapsed_sec_by_method["Random"] += time.perf_counter() - ts
            orderings["Random"] = rand_order

            if include_gnn_explainer and gnn_ctx is not None:
                orderings["GNNExplainer"] = gnn_map[pair_key]

            # Eq. 3 diagnostics against the single-edge sweep (no extra propagation).
            own_term = score_cache.own_term(user, target_item)
            orig_score = float(u_cache.base_scores[target_item])
            decomp_exact_errors.append(abs((own_term + float(np.sum(eq3_terms))) - orig_score))

            if len(loo_order) > 0 and len(eq3_order) > 0 and int(loo_order[0]) != int(eq3_order[0]):
                top1_eq3_disagrees_with_loo += 1

            if len(loo_order) > 0:
                loo_top1 = int(loo_order[0])
                for b_name in top1_matches_by_baseline:
                    if len(orderings[b_name]) > 0 and int(orderings[b_name][0]) == loo_top1:
                        top1_matches_by_baseline[b_name] += 1

            cand_scores = u_cache.perturbed_scores[:, u_cache.candidate_ids]
            pert_target_scores = u_cache.perturbed_scores[:, target_item]
            orig_rank = LightGCN.rank(u_cache.base_scores, target_item, u_cache.candidate_mask)
            smaller_mask = (u_cache.candidate_ids < int(target_item))[None, :]
            pert_ranks = (
                1
                + np.sum(cand_scores > pert_target_scores[:, None], axis=1)
                + np.sum((cand_scores == pert_target_scores[:, None]) & smaller_mask, axis=1)
            )
            rank_changes = pert_ranks - orig_rank
            score_decreases = orig_score - pert_target_scores

            sub_pred = orig_score - eq3_terms
            sub_vs_del_gaps.append(float(np.mean(np.abs(sub_pred - pert_target_scores))))

            down_mask = score_decreases > 1e-9
            total_score_down_edges += int(np.sum(down_mask))
            score_down_rank_worsened += int(np.sum(down_mask & (rank_changes > 0)))
            score_down_rank_unchanged += int(np.sum(down_mask & (rank_changes == 0)))
            score_down_rank_improved += int(np.sum(down_mask & (rank_changes < 0)))
            by_rank = score_down_by_rank.setdefault(int(orig_rank), [0, 0, 0, 0])
            by_rank[0] += int(np.sum(down_mask & (rank_changes == 0)))
            by_rank[1] += int(np.sum(down_mask & (rank_changes < 0)))
            by_rank[2] += int(np.sum(down_mask & (rank_changes > 0)))
            by_rank[3] += int(np.sum(down_mask))

            # Score every method's prefixes in one batched call.
            all_prefixes = [
                orderings[m_name][: min(int(m), len(orderings[m_name]))]
                for m_name in active_methods
                for m in sizes
                if min(int(m), len(orderings[m_name])) > 0
            ]
            u_cache.warm_subsets(np_model, graph, all_prefixes)

            # Joint deletion test for every method and size m.
            joint_by_method: dict[str, dict[int, dict[str, object]]] = {}
            for method_name in active_methods:
                joint = evaluate_joint_removal(
                    np_model,
                    graph,
                    user=user,
                    target_item=target_item,
                    ranked_items=orderings[method_name],
                    sizes=sizes,
                    top_k=top_k,
                    base_scores=u_cache.base_scores,
                    candidate_mask=u_cache.candidate_mask,
                    cache=u_cache,
                )
                joint_by_method[method_name] = joint
                records_by_method[method_name].extend(joint.values())
                ranks_map = {m: int(rec["new_rank"]) for m, rec in joint.items()}
                if case_rows is not None:
                    for m_val, rec in joint.items():
                        case_rows.append(
                            {
                                "user": int(user),
                                "item": int(target_item),
                                "original_rank": int(orig_rank),
                                "method": method_name,
                                "m": int(m_val),
                                "new_rank": int(rec["new_rank"]),
                                "exited": int(bool(rec["exited_top_k"])),
                            }
                        )
                min_sizes_by_method[method_name].append(
                    compute_minimal_explanation_size(ranks_map, k=top_k, max_m=max_m)
                )

            primary_ours = BEAM_SWAP_LOO if BEAM_SWAP_LOO in active_methods else STANDARD_LOO
            if len(case_bank) < 40 and 2 in sizes:
                ours_m2 = joint_by_method[primary_ours].get(2)
                sim_m2 = joint_by_method["Embedding Similarity"].get(2)
                eq3_m2 = joint_by_method["Score Terms (Eq. 3)"].get(2)
                cos_m2 = joint_by_method["CoSRec"].get(2)
                if (
                    ours_m2 is not None
                    and sim_m2 is not None
                    and eq3_m2 is not None
                    and cos_m2 is not None
                    and bool(ours_m2["exited_top_k"])
                    and not bool(sim_m2["exited_top_k"])
                    and not bool(eq3_m2["exited_top_k"])
                ):
                    case_bank.append(
                        {
                            "user": int(user),
                            "target_item": int(target_item),
                            "original_rank": int(orig_rank),
                            "ours_m2": ours_m2,
                            "sim_m2": sim_m2,
                            "eq3_m2": eq3_m2,
                            "cos_m2": cos_m2,
                            "top_loo_details": loo_details[:3],
                        }
                    )

            if tracker is not None:
                elapsed_now = max(time.perf_counter() - t0, 1e-6)
                tracker.update(
                    current=total_pairs,
                    total=max(total_expected_pairs, 1),
                    metrics={
                        "user": f"{user_idx}/{len(workload)}",
                        "pairs/s": round(total_pairs / elapsed_now, 2),
                    },
                )

        if user_idx % 10 == 0 or user_idx == len(workload):
            elapsed = time.perf_counter() - t0
            print(
                f"[eval K={top_k}] {user_idx}/{len(workload)} users ({total_pairs} explanations) in {elapsed:.1f}s",
                flush=True,
            )

    if tracker is not None:
        tracker.complete_stage(f"{stage_label} ({total_pairs} explanations)")

    n_denom = max(total_pairs, 1)
    efficiency_ms = {
        m: float(1000.0 * elapsed_sec_by_method[m] / n_denom) for m in active_methods
    }

    methods_summary: dict[str, dict[str, object]] = {}
    for method_name in active_methods:
        methods_summary[method_name] = {
            "by_size": summarize_deletion_by_size(records_by_method[method_name], sizes=sizes, k=top_k),
            "minimal_size": summarize_minimal_sizes(min_sizes_by_method[method_name], max_m=max_m),
            "ms_per_explanation": efficiency_ms[method_name],
        }
        if method_name in setup_sec_by_method:
            methods_summary[method_name]["one_off_setup_sec"] = setup_sec_by_method[method_name]

    denom_down = max(total_score_down_edges, 1)
    decomp_diagnostics: dict[str, object] = {
        "n_evaluated_recommendations": int(total_pairs),
        "max_eq3_identity_error": float(max(decomp_exact_errors) if decomp_exact_errors else 0.0),
        "mean_abs_gap_subtract_vs_delete": float(np.mean(sub_vs_del_gaps) if sub_vs_del_gaps else 0.0),
        "top1_eq3_vs_loo_disagreement_rate": float(top1_eq3_disagrees_with_loo / n_denom),
        "score_drop_without_rank_drop_rate": float(
            (score_down_rank_unchanged + score_down_rank_improved) / denom_down
        ),
        "score_drop_rank_worsened_rate": float(score_down_rank_worsened / denom_down),
        "score_drop_rank_unchanged_rate": float(score_down_rank_unchanged / denom_down),
        "score_drop_rank_improved_rate": float(score_down_rank_improved / denom_down),
        "total_score_decreasing_single_edges": int(total_score_down_edges),
        "score_drop_by_original_rank": {
            str(r): {
                "n_score_decreasing_edges": c[3],
                "rank_unchanged_rate": c[0] / max(c[3], 1),
                "rank_improved_rate": c[1] / max(c[3], 1),
                "rank_worsened_rate": c[2] / max(c[3], 1),
            }
            for r, c in sorted(score_down_by_rank.items())
        },
        "top1_agreement_with_loo": {
            b_name: float(cnt / n_denom) for b_name, cnt in top1_matches_by_baseline.items()
        },
    }
    return methods_summary, efficiency_ms, decomp_diagnostics, case_bank


def run_retraining_check(
    train_graph: Graph,
    np_model: LightGCN,
    workload: Sequence[tuple[int, Sequence[int]]],
    n_cases: int = 5,
    m_remove: int = 3,
    retrain_epochs: int = 250,
    top_k: int = config.TOP_K,
    tracker: LiveStatusTracker | None = None,
) -> dict[str, object]:
    """Compare frozen-embedding deletion with retraining on G_{-S}.

    A control model is trained on G with the same epoch budget, so that the comparison is not
    confounded by the shorter schedule.
    """
    print(
        f"\n[retraining-check] training {retrain_epochs}-epoch control on full G + comparing {n_cases} cases (m={m_remove})...",
        flush=True,
    )
    if tracker is not None:
        tracker.start_stage(
            "Counterfactual retraining check (with same-budget control)",
            total=max(n_cases * 2 + 1, 1),
            unit="models",
        )

    _, control_model, _ = train_lightgcn(
        train_graph=train_graph,
        n_layers=np_model.L,
        emb_dim=np_model.E0.shape[1],
        epochs=retrain_epochs,
        seed=config.SEED,
        eval_every=0,
        verbose=False,
    )
    step_done = 1
    if tracker is not None:
        tracker.update(current=step_done, metrics={"control": "trained"})

    selected_cases: list[tuple[int, int]] = []
    for u, _ in workload:
        cand_mask = train_graph.candidate_mask(int(u))
        ctrl_scores = control_model.scores(train_graph, int(u))
        ctrl_top = control_model.top_k(ctrl_scores, k=top_k, candidate_mask=cand_mask)
        if len(ctrl_top) > 0:
            # A target near the bottom of the control model's Top-K list.
            selected_cases.append((int(u), int(ctrl_top[min(14, len(ctrl_top) - 1)])))
        if len(selected_cases) >= n_cases:
            break

    frozen_loo_drops: list[int] = []
    retrained_loo_drops: list[int] = []
    frozen_rand_drops: list[int] = []
    retrained_rand_drops: list[int] = []
    frozen_loo_exits = 0
    retrained_loo_exits = 0
    frozen_rand_exits = 0
    retrained_rand_exits = 0
    per_case_rows: list[dict[str, object]] = []

    for idx, (user, target_item) in enumerate(selected_cases, start=1):
        u_cache = build_user_perturbation_cache(control_model, train_graph, user)
        cand_mask = u_cache.candidate_mask
        orig_rank = LightGCN.rank(u_cache.base_scores, target_item, cand_mask)

        loo_order = explain_recommendation(control_model, train_graph, user, target_item, cache=u_cache)
        rand_order = explain_random(train_graph, user, target_item, seed=config.SEED)

        s_loo = [int(x) for x in loo_order[:m_remove]]
        s_rand = [int(x) for x in rand_order[:m_remove]]

        g_minus_loo = train_graph.without_edges(user, s_loo)
        frozen_loo_rank = LightGCN.rank(u_cache.get_subset_scores(control_model, train_graph, s_loo), target_item, cand_mask)

        g_minus_rand = train_graph.without_edges(user, s_rand)
        frozen_rand_rank = LightGCN.rank(u_cache.get_subset_scores(control_model, train_graph, s_rand), target_item, cand_mask)

        _, retrained_loo_model, _ = train_lightgcn(
            train_graph=g_minus_loo,
            n_layers=control_model.L,
            emb_dim=control_model.E0.shape[1],
            epochs=retrain_epochs,
            seed=config.SEED,
            eval_every=0,
            verbose=False,
        )
        step_done += 1
        if tracker is not None:
            tracker.update(current=step_done, metrics={"case": f"{idx}/{len(selected_cases)} LOO"})
        retrained_loo_rank = LightGCN.rank(retrained_loo_model.scores(g_minus_loo, user), target_item, cand_mask)

        _, retrained_rand_model, _ = train_lightgcn(
            train_graph=g_minus_rand,
            n_layers=control_model.L,
            emb_dim=control_model.E0.shape[1],
            epochs=retrain_epochs,
            seed=config.SEED,
            eval_every=0,
            verbose=False,
        )
        step_done += 1
        if tracker is not None:
            tracker.update(current=step_done, metrics={"case": f"{idx}/{len(selected_cases)} Rand"})
        retrained_rand_rank = LightGCN.rank(retrained_rand_model.scores(g_minus_rand, user), target_item, cand_mask)

        frozen_loo_drops.append(frozen_loo_rank - orig_rank)
        retrained_loo_drops.append(retrained_loo_rank - orig_rank)
        frozen_rand_drops.append(frozen_rand_rank - orig_rank)
        retrained_rand_drops.append(retrained_rand_rank - orig_rank)

        frozen_loo_exits += int(frozen_loo_rank > top_k)
        retrained_loo_exits += int(retrained_loo_rank > top_k)
        frozen_rand_exits += int(frozen_rand_rank > top_k)
        retrained_rand_exits += int(retrained_rand_rank > top_k)

        per_case_rows.append(
            {
                "user": user,
                "target_item": target_item,
                "control_original_rank": orig_rank,
                "frozen_loo_rank": frozen_loo_rank,
                "retrained_loo_rank": retrained_loo_rank,
                "frozen_rand_rank": frozen_rand_rank,
                "retrained_rand_rank": retrained_rand_rank,
            }
        )
        print(
            f"  [case {idx}/{len(selected_cases)}] u={user}, item={target_item} (ctrl rank {orig_rank}) | "
            f"LOO rank: frozen={frozen_loo_rank}, retrained={retrained_loo_rank} | "
            f"Rand rank: frozen={frozen_rand_rank}, retrained={retrained_rand_rank}",
            flush=True,
        )

    if tracker is not None:
        tracker.complete_stage("Counterfactual retraining check")

    n = max(len(selected_cases), 1)
    return {
        "n_cases": len(selected_cases),
        "m_remove": m_remove,
        "retrain_epochs": retrain_epochs,
        "frozen_loo_mean_rank_drop": float(np.mean(frozen_loo_drops)),
        "retrained_loo_mean_rank_drop": float(np.mean(retrained_loo_drops)),
        "frozen_loo_exit_rate": float(frozen_loo_exits / n),
        "retrained_loo_exit_rate": float(retrained_loo_exits / n),
        "frozen_random_mean_rank_drop": float(np.mean(frozen_rand_drops)),
        "retrained_random_mean_rank_drop": float(np.mean(retrained_rand_drops)),
        "frozen_random_exit_rate": float(frozen_rand_exits / n),
        "retrained_random_exit_rate": float(retrained_rand_exits / n),
        "cases": per_case_rows,
    }


def _write_csv_tables(
    out_dir: Path,
    main_methods: Mapping[str, Mapping[str, object]],
    layer_results: Mapping[int, Mapping[str, object]],
    key_sizes: Sequence[int] = config.EXPLANATION_SIZES,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "rq1_rq2_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["Method", "Time_ms_per_expl"]
        for m in key_sizes:
            header.extend([f"ExitRate_m{m}", f"MeanRankDrop_m{m}"])
        writer.writerow(header)
        for method, data in main_methods.items():
            row: list[object] = [method, round(float(data["ms_per_explanation"]), 3)]
            by_size = data["by_size"]
            for m in key_sizes:
                row.append(round(float(by_size[m]["top_k_exit_rate"]), 4))
                row.append(round(float(by_size[m]["mean_rank_drop"]), 2))
            writer.writerow(row)

    with (out_dir / "rq3_minimal_size.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Method",
                "ExitWithin10Rate",
                "FailureRateAt10",
                "MeanMinSize_IfExited",
                "MedianMinSize_IfExited",
                "MeanMinSize_Penalized",
                "Time_ms_per_expl",
            ]
        )
        for method, data in main_methods.items():
            ms = data["minimal_size"]
            writer.writerow(
                [
                    method,
                    round(float(ms["exit_within_max_rate"]), 4),
                    round(float(ms["failure_rate"]), 4),
                    round(float(ms["mean_min_size_if_exited"]), 2),
                    round(float(ms["median_min_size_if_exited"]), 2),
                    round(float(ms["mean_min_size_penalized"]), 2),
                    round(float(data["ms_per_explanation"]), 3),
                ]
            )

    with (out_dir / "rq4_layer_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Layers_L",
                "Recall@20",
                "NDCG@20",
                "BeamSwapLOO_Exit_m5",
                "StandardLOO_Exit_m5",
                "CoSRec_Exit_m5",
                "ScoreTerms_Exit_m5",
                "EmbSim_Exit_m5",
                "Random_Exit_m5",
            ]
        )
        for l_val in sorted(layer_results):
            lr = layer_results[l_val]
            rec = lr["rec_metrics"]
            meth = lr["methods"]
            writer.writerow(
                [
                    l_val,
                    round(float(rec["recall@20"]), 4),
                    round(float(rec["ndcg@20"]), 4),
                    round(float(meth[BEAM_SWAP_LOO]["by_size"][5]["top_k_exit_rate"]), 4),
                    round(float(meth[STANDARD_LOO]["by_size"][5]["top_k_exit_rate"]), 4),
                    round(float(meth["CoSRec"]["by_size"][5]["top_k_exit_rate"]), 4),
                    round(float(meth["Score Terms (Eq. 3)"]["by_size"][5]["top_k_exit_rate"]), 4),
                    round(float(meth["Embedding Similarity"]["by_size"][5]["top_k_exit_rate"]), 4),
                    round(float(meth["Random"]["by_size"][5]["top_k_exit_rate"]), 4),
                ]
            )


def _write_markdown_report(
    out_dir: Path,
    rec_metrics_l3: Mapping[str, float],
    ceiling_l3: Mapping[str, float],
    decomp_diag: Mapping[str, object],
    main_methods: Mapping[str, Mapping[str, object]],
    k_sensitivity: Mapping[int, Mapping[str, Mapping[str, object]]],
    simgcl_summary: Mapping[str, object] | None,
    layer_results: Mapping[int, Mapping[str, object]],
    retrain_check: Mapping[str, object],
    gowalla_summary: Mapping[str, object] | None,
    ml1m_summary: Mapping[str, object] | None,
    qualitative_examples: Sequence[str],
    key_sizes: Sequence[int] = config.EXPLANATION_SIZES,
) -> Path:
    report_path = out_dir / "RESULTS_REPORT.md"
    sec = 3

    lines: list[str] = [
        "# Experimental Results Report — Post-hoc Explanations for Graph-based Recommenders",
        "",
        "## 1. Backbone Performance and Full-History Removal Ceiling (MovieLens 100K, `u1.base` / `u1.test`)",
        "",
        f"- **LightGCN (`L=3, d=64, seed=2020`)**: `Recall@20 = {rec_metrics_l3['recall@20']:.4f}`, `Precision@20 = {rec_metrics_l3['precision@20']:.4f}`, `NDCG@20 = {rec_metrics_l3['ndcg@20']:.4f}`",
        f"- **Full-history removal ceiling (without retraining)**: removing all of a user's edges pushes **`{100.0 * ceiling_l3['all_top_k_ceiling_exit_rate']:.1f}%`** of Top-20 recommendations out of Top-20 (`{100.0 * ceiling_l3['ranks_1_to_half_k_exit_rate']:.1f}%` for Ranks 1–10 vs. `{100.0 * ceiling_l3['boundary_ranks_exit_rate']:.1f}%` for Boundary Ranks 15–20; mean user-embedding cosine `{ceiling_l3['mean_user_embedding_cosine_after_full_removal']:.3f}` due to layer-0 own term $\\alpha_0 e_u^{(0)}$).",
        "",
        "## 2. Score Terms (Eq. 3) versus Rank Changes",
        "",
        f"- **Equation (3) exactness**: max numerical error `{float(decomp_diag['max_eq3_identity_error']):.2e}`",
        f"- **Score-drop without rank-drop rate**: **`{100.0 * float(decomp_diag['score_drop_without_rank_drop_rate']):.1f}%`** of single-edge deletions that lower $\\hat{{y}}_{{ui}}$ fail to worsen $i$'s rank (`{100.0 * float(decomp_diag['score_drop_rank_unchanged_rate']):.1f}%` unchanged, `{100.0 * float(decomp_diag['score_drop_rank_improved_rate']):.1f}%` rank actually *improves*).",
        f"- **Top-1 disagreement between Score Terms Eq. (3) and true Rank Drop**: **`{100.0 * float(decomp_diag['top1_eq3_vs_loo_disagreement_rate']):.1f}%`**.",
        "",
        f"## {sec}. Main Comparison on MovieLens 100K (`K = 20`): Deletion Success Rate, Rank Drop, Minimal Size & Efficiency",
        "",
        f"### {sec}a. Deletion Success Rate (Top-20 Exit Rate, %)",
        "",
        "| Method | " + " | ".join(f"$m={m}$" for m in key_sizes) + " |",
        "|---|" + "|".join("---:" for _ in key_sizes) + "|",
    ]
    for method, data in main_methods.items():
        by_size = data["by_size"]
        vals = " | ".join(f"{100.0 * float(by_size[m]['top_k_exit_rate']):.1f}%" for m in key_sizes)
        lines.append(f"| {method} | {vals} |")

    lines.extend(
        [
            "",
            f"### {sec}b. Mean Rank Deterioration ($\\Delta r = r_{{-S}}(u,i) - r_{{\\mathcal{{G}}}}(u,i)$)",
            "",
            "| Method | " + " | ".join(f"$m={m}$" for m in key_sizes) + " |",
            "|---|" + "|".join("---:" for _ in key_sizes) + "|",
        ]
    )
    for method, data in main_methods.items():
        by_size = data["by_size"]
        vals = " | ".join(f"{float(by_size[m]['mean_rank_drop']):.2f}" for m in key_sizes)
        lines.append(f"| {method} | {vals} |")

    lines.extend(
        [
            "",
            f"### {sec}c. Minimal Explanation Size ($m^* \\le 10$), Failure Rate at $m=10$, and Runtime Efficiency",
            "",
            "| Method | Success ($m \\le 10$) | Failure Rate ($m=10$) | Mean $m^*$ (exited) | Penalised Mean $m^*$ | Time / Explanation |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method, data in main_methods.items():
        ms = data["minimal_size"]
        lines.append(
            f"| {method} | {100.0 * float(ms['exit_within_max_rate']):.1f}% | "
            f"{100.0 * float(ms['failure_rate']):.1f}% | "
            f"{float(ms['mean_min_size_if_exited']):.2f} | "
            f"{float(ms['mean_min_size_penalized']):.2f} | "
            f"{float(data['ms_per_explanation']):.2f} ms |"
        )

    if k_sensitivity:
        sec += 1
        ks = sorted(k_sensitivity.keys())
        lines.extend(
            [
                "",
                f"## {sec}. List-Length Sensitivity $K \\in \\{{1, 10, 20, 50\\}}$ (Exit Rate at $m = 5$; $K=1$ matches CoSRec `Success@1`)",
                "",
                "| Method | " + " | ".join(f"Exit@{k} ($m=5$)" for k in ks) + " |",
                "|---|" + "|".join("---:" for _ in ks) + "|",
            ]
        )
        ref_methods = list(k_sensitivity[ks[0]].keys())
        for method in ref_methods:
            vals = " | ".join(
                f"{100.0 * float(k_sensitivity[k][method]['by_size'][5]['top_k_exit_rate']):.1f}%"
                for k in ks
            )
            lines.append(f"| {method} | {vals} |")

    if simgcl_summary is not None:
        sec += 1
        s_rec = simgcl_summary["rec_metrics"]
        s_meth = simgcl_summary["methods"]
        lines.extend(
            [
                "",
                f"## {sec}. Second Recommender Model: SimGCL (`Recall@20 = {s_rec['recall@20']:.4f}`, `NDCG@20 = {s_rec['ndcg@20']:.4f}`)",
                "",
                "| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method, data in s_meth.items():
            bs = data["by_size"]
            ms = data["minimal_size"]
            lines.append(
                f"| {method} | {100.0 * float(bs[1]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[3]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[5]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[10]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(ms['failure_rate']):.1f}% | "
                f"{float(ms['mean_min_size_penalized']):.2f} | "
                f"{float(data['ms_per_explanation']):.2f} ms |"
            )

    sec += 1
    lines.extend(
        [
            "",
            f"## {sec}. RQ4 — Propagation Depth Sweep $L \\in \\{{1, 2, 3, 4\\}}$",
            "",
            "| Layers $L$ | Recall@20 | NDCG@20 | Beam+Swap LOO Exit ($m=5$) | Leave-One-Out Exit ($m=5$) | CoSRec Exit ($m=5$) | Score Eq.(3) Exit ($m=5$) | Emb. Sim. Exit ($m=5$) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for l_val in sorted(layer_results):
        lr = layer_results[l_val]
        rec = lr["rec_metrics"]
        meth = lr["methods"]
        lines.append(
            f"| {l_val} | {float(rec['recall@20']):.4f} | {float(rec['ndcg@20']):.4f} | "
            f"{100.0 * float(meth[BEAM_SWAP_LOO]['by_size'][5]['top_k_exit_rate']):.1f}% | "
            f"{100.0 * float(meth[STANDARD_LOO]['by_size'][5]['top_k_exit_rate']):.1f}% | "
            f"{100.0 * float(meth['CoSRec']['by_size'][5]['top_k_exit_rate']):.1f}% | "
            f"{100.0 * float(meth['Score Terms (Eq. 3)']['by_size'][5]['top_k_exit_rate']):.1f}% | "
            f"{100.0 * float(meth['Embedding Similarity']['by_size'][5]['top_k_exit_rate']):.1f}% |"
        )

    if gowalla_summary is not None:
        sec += 1
        g_rec = gowalla_summary["rec_metrics"]
        g_meth = gowalla_summary["methods"]
        lines.extend(
            [
                "",
                f"## {sec}. Sparsity Extension: Gowalla (`density = 0.00084`, `Recall@20 = {g_rec['recall@20']:.4f}`, `NDCG@20 = {g_rec['ndcg@20']:.4f}`)",
                "",
                "| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method, data in g_meth.items():
            bs = data["by_size"]
            ms = data["minimal_size"]
            lines.append(
                f"| {method} | {100.0 * float(bs[1]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[3]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[5]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[10]['top_k_exit_rate']):.1f}% | "
                f"{float(bs[10]['mean_rank_drop']):.2f} | "
                f"{100.0 * float(ms['failure_rate']):.1f}% | "
                f"{float(ms['mean_min_size_penalized']):.2f} | "
                f"{float(data['ms_per_explanation']):.2f} ms |"
            )

    if ml1m_summary is not None:
        sec += 1
        m1_rec = ml1m_summary["rec_metrics"]
        m1_meth = ml1m_summary["methods"]
        lines.extend(
            [
                "",
                f"## {sec}. Scale Extension: MovieLens 1M (`Recall@20 = {m1_rec['recall@20']:.4f}`, `NDCG@20 = {m1_rec['ndcg@20']:.4f}`)",
                "",
                "| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method, data in m1_meth.items():
            bs = data["by_size"]
            ms = data["minimal_size"]
            lines.append(
                f"| {method} | {100.0 * float(bs[1]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[3]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[5]['top_k_exit_rate']):.1f}% | "
                f"{100.0 * float(bs[10]['top_k_exit_rate']):.1f}% | "
                f"{float(bs[10]['mean_rank_drop']):.2f} | "
                f"{100.0 * float(ms['failure_rate']):.1f}% | "
                f"{float(ms['mean_min_size_penalized']):.2f} | "
                f"{float(data['ms_per_explanation']):.2f} ms |"
            )

    sec += 1
    lines.extend(
        [
            "",
            f"## {sec}. Frozen Propagation vs. Full Counterfactual Retraining Check",
            "",
            f"- **Sample**: `{retrain_check['n_cases']}` recommendations, $m = {retrain_check['m_remove']}$, retrained for `{retrain_check['retrain_epochs']}` epochs.",
            f"- **Leave-One-Out ($S$)**: Frozen mean rank drop = **`{float(retrain_check['frozen_loo_mean_rank_drop']):.2f}`** (exit `{100.0 * float(retrain_check['frozen_loo_exit_rate']):.1f}%`) vs. Retrained mean rank drop = **`{float(retrain_check['retrained_loo_mean_rank_drop']):.2f}`** (exit `{100.0 * float(retrain_check['retrained_loo_exit_rate']):.1f}%`).",
            f"- **Random ($S_{{\\text{{rand}}}}$)**: Frozen mean rank drop = `{float(retrain_check['frozen_random_mean_rank_drop']):.2f}` vs. Retrained mean rank drop = `{float(retrain_check['retrained_random_mean_rank_drop']):.2f}`.",
            "",
            f"## {sec + 1}. Example Explanations (MovieLens 100K)",
            "",
        ]
    )
    for ex in qualitative_examples:
        lines.append(f"- {ex}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full post-hoc explanation benchmark suite.")
    parser.add_argument("--n-users", type=int, default=40, help="Sampled users for main RQ1-RQ3 evaluation")
    parser.add_argument("--targets-per-user", type=int, default=5, help="Target Top-K items per user")
    parser.add_argument("--rq4-users", type=int, default=30, help="Sampled users for RQ4 layer sweep & K-sensitivity")
    parser.add_argument("--sweep-epochs", type=int, default=400, help="Matched epoch budget across SimGCL & RQ4 layers")
    parser.add_argument("--main-epochs", type=int, default=config.EPOCHS, help="Epochs of the main LightGCN (L=3)")
    parser.add_argument("--simgcl-epochs", type=int, default=None, help="Epochs of SimGCL (default: --sweep-epochs)")
    parser.add_argument("--layer-epochs", type=int, nargs=4, default=None,
                        help="Epochs for L=1,2,3,4 in the layer sweep (default: --sweep-epochs for all)")
    parser.add_argument("--cosrec-epochs", type=int, default=20, help="CoSRec retention mask steps")
    parser.add_argument("--gnn-epochs", type=int, default=25, help="GNNExplainer mask steps")
    parser.add_argument("--retrain-cases", type=int, default=5, help="Cases for counterfactual retraining check")
    parser.add_argument("--retrain-epochs", type=int, default=200, help="Epochs per counterfactual retraining run")
    parser.add_argument("--skip-simgcl", action="store_true", help="Skip SimGCL second-recommender experiment")
    parser.add_argument("--include-gowalla", action="store_true", help="Run Gowalla sparsity extension")
    parser.add_argument("--gowalla-epochs", type=int, default=50, help="Training epochs for Gowalla LightGCN")
    parser.add_argument("--include-ml1m", action="store_true", help="Run MovieLens 1M scale extension")
    parser.add_argument("--ml1m-epochs", type=int, default=150, help="Training epochs for MovieLens 1M LightGCN")
    parser.add_argument("--force-retrain-backbone", action="store_true", help="Force retraining backbone checkpoints")
    args = parser.parse_args()
    simgcl_epochs = args.simgcl_epochs if args.simgcl_epochs is not None else args.sweep_epochs
    layer_epochs = dict(zip(config.LAYER_SWEEP, args.layer_epochs or [args.sweep_epochs] * len(config.LAYER_SWEEP)))

    rt_info = configure_compute_runtime(high_priority=True)
    print(f"[runtime] {rt_info}", flush=True)

    upcoming = [
        f"Training LIGHTGCN (L=3, ep={args.main_epochs}, ml-100k)",
        "Compute Theoretical Full-History Removal Ceiling",
        "RQ1-RQ3 Main Benchmark (MovieLens 100K, K=20)",
    ]
    for k_val in config.K_SENSITIVITY:
        upcoming.append(f"List-Length Sensitivity (K={k_val})")
    if not args.skip_simgcl:
        upcoming.append(f"Training SIMGCL (L=3, ep={simgcl_epochs}, ml-100k)")
        upcoming.append("SimGCL Explanations (MovieLens 100K, K=20)")
    for l_val in config.LAYER_SWEEP:
        upcoming.append(f"RQ4 Layer Depth Evaluation (L={l_val})")
    if args.include_gowalla:
        upcoming.append(f"Training LIGHTGCN (L=3, ep={args.gowalla_epochs}, gowalla)")
        upcoming.append("Gowalla Sparsity Benchmark (K=20)")
    if args.include_ml1m:
        upcoming.append(f"Training LIGHTGCN (L=3, ep={args.ml1m_epochs}, ml-1m)")
        upcoming.append("MovieLens 1M Scale Benchmark (K=20)")
    upcoming.extend(
        [
            "Counterfactual retraining check (with same-budget control)",
            "Generate Report",
        ]
    )

    tracker = LiveStatusTracker(
        title="Post-hoc Explanations for Graph Recommenders — Full Benchmark",
        upcoming_stages=upcoming,
        runtime_info=rt_info,
    )

    t_start = time.perf_counter()
    train_df, test_df = load_movielens_split(config.RAW_DATA_DIR, fold=config.DEFAULT_FOLD)
    titles = load_movie_titles(config.RAW_DATA_DIR).to_dict()
    train_graph = Graph.from_dataframe(train_df, N_USERS, N_ITEMS)
    test_items = build_user_item_dict(test_df)

    # Main LightGCN (L=3) and removal ceiling.
    torch_l3, np_l3, rec_metrics_l3 = load_or_train_recommender(
        train_graph,
        test_items,
        dataset="ml-100k",
        model_type="lightgcn",
        n_layers=config.N_LAYERS,
        epochs=args.main_epochs,
        retrain=args.force_retrain_backbone,
        tracker=tracker,
    )

    tracker.start_stage("Compute Theoretical Full-History Removal Ceiling", total=N_USERS, unit="users")
    ceiling_l3 = compute_removal_ceiling(np_l3, train_graph, top_k=config.TOP_K)
    tracker.complete_stage(
        f"Removal Ceiling: {100.0 * ceiling_l3['all_top_k_ceiling_exit_rate']:.1f}% Top-20 exit"
    )

    # Main comparison on MovieLens 100K (K=20).
    workload = select_evaluation_users_and_targets(
        np_l3, train_graph, n_users=args.n_users, targets_per_user=args.targets_per_user, top_k=config.TOP_K
    )
    main_methods, efficiency_ms, decomp_diag, case_bank = evaluate_all_methods(
        torch_l3,
        np_l3,
        train_graph,
        workload=workload,
        sizes=config.ALL_EXPLANATION_SIZES,
        top_k=config.TOP_K,
        max_m=config.MAX_EXPLANATION_SIZE,
        cosrec_epochs=args.cosrec_epochs,
        gnn_epochs=args.gnn_epochs,
        include_gnn_explainer=True,
        tracker=tracker,
        stage_label="RQ1-RQ3 Main Benchmark (MovieLens 100K, K=20)",
    )

    k_sensitivity: dict[int, dict[str, dict[str, object]]] = {}
    for k_val in config.K_SENSITIVITY:
        t_per_u = 1 if k_val == 1 else 4
        n_u_k = args.n_users if k_val == 1 else args.rq4_users
        wk = select_evaluation_users_and_targets(
            np_l3, train_graph, n_users=n_u_k, targets_per_user=t_per_u, top_k=k_val
        )
        k_meth, _, _, _ = evaluate_all_methods(
            torch_l3,
            np_l3,
            train_graph,
            workload=wk,
            sizes=config.ALL_EXPLANATION_SIZES,
            top_k=k_val,
            max_m=config.MAX_EXPLANATION_SIZE,
            cosrec_epochs=args.cosrec_epochs,
            include_gnn_explainer=False,
            tracker=tracker,
            stage_label=f"List-Length Sensitivity (K={k_val})",
        )
        k_sensitivity[int(k_val)] = k_meth

    simgcl_summary: dict[str, object] | None = None
    if not args.skip_simgcl:
        torch_sim, np_sim, rec_sim = load_or_train_recommender(
            train_graph,
            test_items,
            dataset="ml-100k",
            model_type="simgcl",
            n_layers=config.N_LAYERS,
            epochs=simgcl_epochs,
            retrain=args.force_retrain_backbone,
            tracker=tracker,
        )
        w_sim = select_evaluation_users_and_targets(
            np_sim, train_graph, n_users=args.rq4_users, targets_per_user=5, top_k=config.TOP_K
        )
        sim_meth, _, _, _ = evaluate_all_methods(
            torch_sim,
            np_sim,
            train_graph,
            workload=w_sim,
            sizes=config.ALL_EXPLANATION_SIZES,
            top_k=config.TOP_K,
            max_m=config.MAX_EXPLANATION_SIZE,
            cosrec_epochs=args.cosrec_epochs,
            include_gnn_explainer=False,
            tracker=tracker,
            stage_label="SimGCL Explanations (MovieLens 100K, K=20)",
        )
        simgcl_summary = {"rec_metrics": rec_sim, "methods": sim_meth}

    layer_results: dict[int, dict[str, object]] = {}
    for l_val in config.LAYER_SWEEP:
        t_mod, n_mod, r_met = load_or_train_recommender(
            train_graph,
            test_items,
            dataset="ml-100k",
            model_type="lightgcn",
            n_layers=l_val,
            epochs=layer_epochs[l_val],
            retrain=args.force_retrain_backbone,
            tracker=tracker,
        )
        w_l = select_evaluation_users_and_targets(
            n_mod, train_graph, n_users=args.rq4_users, targets_per_user=5, top_k=config.TOP_K
        )
        m_sum_l, _, _, _ = evaluate_all_methods(
            t_mod,
            n_mod,
            train_graph,
            workload=w_l,
            sizes=config.ALL_EXPLANATION_SIZES,
            top_k=config.TOP_K,
            max_m=config.MAX_EXPLANATION_SIZE,
            cosrec_epochs=args.cosrec_epochs,
            include_gnn_explainer=False,
            tracker=tracker,
            stage_label=f"RQ4 Layer Depth Evaluation (L={l_val})",
        )
        layer_results[int(l_val)] = {"rec_metrics": r_met, "methods": m_sum_l}

    gowalla_summary: dict[str, object] | None = None
    if args.include_gowalla:
        g_graph, g_test = load_dataset_graph("gowalla")
        t_gow, n_gow, r_gow = load_or_train_recommender(
            g_graph,
            g_test,
            dataset="gowalla",
            model_type="lightgcn",
            n_layers=config.N_LAYERS,
            epochs=args.gowalla_epochs,
            retrain=args.force_retrain_backbone,
            tracker=tracker,
        )
        w_gow = select_evaluation_users_and_targets(
            n_gow, g_graph, n_users=25, targets_per_user=4, top_k=config.TOP_K
        )
        gow_meth, _, _, _ = evaluate_all_methods(
            t_gow,
            n_gow,
            g_graph,
            workload=w_gow,
            sizes=config.ALL_EXPLANATION_SIZES,
            top_k=config.TOP_K,
            max_m=config.MAX_EXPLANATION_SIZE,
            cosrec_epochs=10,
            include_gnn_explainer=False,
            tracker=tracker,
            stage_label="Gowalla Sparsity Benchmark (K=20)",
        )
        gowalla_summary = {"rec_metrics": r_gow, "methods": gow_meth}

    ml1m_summary: dict[str, object] | None = None
    if args.include_ml1m:
        m1_graph, m1_test = load_dataset_graph("ml-1m")
        t_m1, n_m1, r_m1 = load_or_train_recommender(
            m1_graph,
            m1_test,
            dataset="ml-1m",
            model_type="lightgcn",
            n_layers=config.N_LAYERS,
            epochs=args.ml1m_epochs,
            retrain=args.force_retrain_backbone,
            tracker=tracker,
        )
        w_m1 = select_evaluation_users_and_targets(
            n_m1, m1_graph, n_users=25, targets_per_user=4, top_k=config.TOP_K
        )
        m1_meth, _, _, _ = evaluate_all_methods(
            t_m1,
            n_m1,
            m1_graph,
            workload=w_m1,
            sizes=config.ALL_EXPLANATION_SIZES,
            top_k=config.TOP_K,
            max_m=config.MAX_EXPLANATION_SIZE,
            cosrec_epochs=10,
            include_gnn_explainer=False,
            tracker=tracker,
            stage_label="MovieLens 1M Scale Benchmark (K=20)",
        )
        ml1m_summary = {"rec_metrics": r_m1, "methods": m1_meth}

    # Frozen deletion vs. retraining.
    retrain_check = run_retraining_check(
        train_graph,
        np_l3,
        workload=workload,
        n_cases=args.retrain_cases,
        m_remove=3,
        retrain_epochs=args.retrain_epochs,
        tracker=tracker,
    )

    # Example explanations.
    qualitative_sentences: list[str] = []
    for case in case_bank[:6]:
        rec_m2 = case["ours_m2"]
        sim_m2 = case["sim_m2"]
        eq3_m2 = case["eq3_m2"]
        cos_m2 = case["cos_m2"]
        sent = format_explanation(
            target_item=int(case["target_item"]),
            selected_items=rec_m2["removed_items"],
            movie_titles=titles,
            original_rank=int(rec_m2["original_rank"]),
            new_rank=int(rec_m2["new_rank"]),
            top_k=config.TOP_K,
        )
        sent += (
            f" (User #{case['user']}; at m=2, CoSRec moves rank to {cos_m2['new_rank']}, "
            f"Emb. Sim. to {sim_m2['new_rank']}, Score Eq.3 to {eq3_m2['new_rank']}.)"
        )
        qualitative_sentences.append(sent)

    # Tables, JSON and the Markdown report.
    tracker.start_stage("Generate Report", total=5, unit="files")
    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_tables(out_dir, main_methods, layer_results)

    full_payload = {
        "runtime": rt_info,
        "backbone_l3_metrics": rec_metrics_l3,
        "removal_ceiling_l3": ceiling_l3,
        "decomposition_diagnostics": decomp_diag,
        "rq1_rq3_methods": {
            m: {
                "by_size": {str(k): v for k, v in d["by_size"].items()},
                "minimal_size": d["minimal_size"],
                "ms_per_explanation": d["ms_per_explanation"],
            }
            for m, d in main_methods.items()
        },
        "k_sensitivity": {
            str(k_val): {
                m: {
                    "by_size": {str(sz): v for sz, v in md["by_size"].items()},
                    "minimal_size": md["minimal_size"],
                }
                for m, md in k_dict.items()
            }
            for k_val, k_dict in k_sensitivity.items()
        },
        "simgcl_comparison": (
            None
            if simgcl_summary is None
            else {
                "rec_metrics": simgcl_summary["rec_metrics"],
                "methods": {
                    m: {
                        "by_size": {str(sz): v for sz, v in md["by_size"].items()},
                        "minimal_size": md["minimal_size"],
                    }
                    for m, md in simgcl_summary["methods"].items()  # type: ignore[union-attr]
                },
            }
        ),
        "rq4_layer_sweep": {
            str(l_val): {
                "rec_metrics": lr["rec_metrics"],
                "methods": {
                    m: {
                        "by_size": {str(k): v for k, v in md["by_size"].items()},
                        "minimal_size": md["minimal_size"],
                    }
                    for m, md in lr["methods"].items()
                },
            }
            for l_val, lr in layer_results.items()
        },
        "gowalla_extension": (
            None
            if gowalla_summary is None
            else {
                "rec_metrics": gowalla_summary["rec_metrics"],
                "methods": {
                    m: {
                        "by_size": {str(sz): v for sz, v in md["by_size"].items()},
                        "minimal_size": md["minimal_size"],
                        "ms_per_explanation": md["ms_per_explanation"],
                    }
                    for m, md in gowalla_summary["methods"].items()  # type: ignore[union-attr]
                },
            }
        ),
        "ml1m_extension": (
            None
            if ml1m_summary is None
            else {
                "rec_metrics": ml1m_summary["rec_metrics"],
                "methods": {
                    m: {
                        "by_size": {str(sz): v for sz, v in md["by_size"].items()},
                        "minimal_size": md["minimal_size"],
                        "ms_per_explanation": md["ms_per_explanation"],
                    }
                    for m, md in ml1m_summary["methods"].items()  # type: ignore[union-attr]
                },
            }
        ),
        "retraining_check": retrain_check,
        "qualitative_examples": qualitative_sentences,
        "elapsed_total_sec": float(time.perf_counter() - t_start),
    }
    (out_dir / "experiment_results.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    report_path = _write_markdown_report(
        out_dir,
        rec_metrics_l3=rec_metrics_l3,
        ceiling_l3=ceiling_l3,
        decomp_diag=decomp_diag,
        main_methods=main_methods,
        k_sensitivity=k_sensitivity,
        simgcl_summary=simgcl_summary,
        layer_results=layer_results,
        retrain_check=retrain_check,
        gowalla_summary=gowalla_summary,
        ml1m_summary=ml1m_summary,
        qualitative_examples=qualitative_sentences,
    )
    tracker.complete_stage("Generated CSVs and RESULTS_REPORT.md")
    tracker.finish_all(f"Finished full benchmark in {time.perf_counter() - t_start:.1f}s")
    print(f"\n[done] saved full report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
