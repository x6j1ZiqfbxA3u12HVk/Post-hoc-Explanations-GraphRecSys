"""Human-readable recommendation explanation demo using Leave-One-Out (LOO).

Loads the cached MovieLens 100K LightGCN checkpoint, runs the existing Leave-One-Out
ordering and joint-removal evaluator for a single recommendation, and prints a plain-language
explanation with resolved movie titles and user star ratings.

Usage:
    python -m experiments.demo_loo_explanation
    python -m experiments.demo_loo_explanation --user 511 --item 422 --m 3 --top-k 20
"""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
import sys
from typing import Mapping

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.movielens100k import N_ITEMS, N_USERS, load_movie_titles, load_movielens_split
from experiments.run_experiment import select_evaluation_users_and_targets
from explanations.leave_one_out import (
    UserPerturbationCache,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_recommendation_from_cache,
)
from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache
from models.torch_lightgcn import TorchLightGCN
from training.train import default_checkpoint_path


def extract_user_ratings(train_df: pd.DataFrame, user: int) -> dict[int, int | float]:
    """Return `{item_id: rating}` from `train_df` for `user` when ratings are present."""
    if "rating" not in train_df.columns:
        return {}
    rows = train_df.loc[train_df["user_id"] == int(user), ["item_id", "rating"]]
    ratings: dict[int, int | float] = {}
    for item_id, rating in rows.itertuples(index=False):
        val = float(rating)
        ratings[int(item_id)] = int(val) if val.is_integer() else round(val, 1)
    return ratings


def _resolve_title(item_id: int, movie_titles: Mapping[int, str]) -> str:
    raw = movie_titles.get(int(item_id))
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return f"Item #{int(item_id)}"
    text = str(raw).strip()
    return text if text else f"Item #{int(item_id)}"


def _has_known_title(item_id: int, movie_titles: Mapping[int, str]) -> bool:
    raw = movie_titles.get(int(item_id))
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return False
    return bool(str(raw).strip())


def build_loo_explanation(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    movie_titles: Mapping[int, str],
    m: int = 3,
    top_k: int = config.TOP_K,
    user_ratings: Mapping[int, int | float] | None = None,
    cache: UserPerturbationCache | None = None,
) -> dict[str, object]:
    """Compute a single LOO explanation and joint-removal check using existing evaluators."""
    user = int(user)
    target_item = int(target_item)
    m = int(m)
    top_k = int(top_k)

    if not (0 <= user < graph.n_users):
        raise ValueError(f"User ID {user} is outside valid range [0, {graph.n_users - 1}].")
    if not (0 <= target_item < graph.n_items):
        raise ValueError(f"Item ID {target_item} is outside valid range [0, {graph.n_items - 1}].")
    if m < 1:
        raise ValueError(f"Number of influential interactions m must be >= 1, got {m}.")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    active_cache = (
        cache
        if (cache is not None and cache.user == user)
        else build_user_perturbation_cache(model, graph, user)
    )
    if not active_cache.candidate_mask[target_item]:
        raise ValueError(
            f"Item {target_item} ({_resolve_title(target_item, movie_titles)}) is already in "
            f"user {user}'s training history and cannot be evaluated as a candidate recommendation."
        )

    loo_order, loo_details = explain_recommendation_from_cache(active_cache, target_item)
    joint = evaluate_joint_removal(
        model,
        graph,
        user=user,
        target_item=target_item,
        ranked_items=loo_order,
        sizes=(m,),
        top_k=top_k,
        cache=active_cache,
    )[m]

    selected_count = int(joint["removed_count"])
    ratings_map = user_ratings if user_ratings is not None else {}
    influential_items: list[dict[str, object]] = []
    for idx in range(selected_count):
        detail = loo_details[idx]
        hist_id = int(detail["item_id"])
        influential_items.append(
            {
                "position": idx + 1,
                "item_id": hist_id,
                "title": _resolve_title(hist_id, movie_titles),
                "rating": ratings_map.get(hist_id),
                "single_new_rank": int(detail["new_rank"]),
                "single_rank_drop": int(detail["rank_drop"]),
            }
        )

    return {
        "user": user,
        "target_item": target_item,
        "target_title": _resolve_title(target_item, movie_titles),
        "history_size": int(len(active_cache.history)),
        "requested_m": m,
        "removed_count": selected_count,
        "top_k": top_k,
        "original_rank": int(joint["original_rank"]),
        "new_rank": int(joint["new_rank"]),
        "joint_rank_drop": int(joint["rank_drop"]),
        "exited_top_k": bool(joint["exited_top_k"]),
        "loo_ordering": [int(x) for x in loo_order],
        "removed_items": [int(x) for x in joint["removed_items"]],
        "influential_items": influential_items,
    }


def format_human_loo_explanation(record: Mapping[str, object]) -> str:
    """Render a plain-language explanation from `build_loo_explanation` output."""
    target_title = str(record["target_title"])
    original_rank = int(record["original_rank"])
    new_rank = int(record["new_rank"])
    top_k = int(record["top_k"])
    removed_count = int(record["removed_count"])
    exited_top_k = bool(record["exited_top_k"])
    influential_items = list(record["influential_items"])  # type: ignore[arg-type]

    rule = "-" * 58
    lines = [
        rule,
        "WHY DID YOU RECEIVE THIS RECOMMENDATION?",
        rule,
        "",
        f"Recommended movie: {target_title}",
        f"Original ranking: #{original_rank}",
        f"Recommendation list: Top-{top_k}",
        "",
    ]

    if not influential_items:
        lines.append("No previous movie interactions were available to explain this recommendation.")
    else:
        lines.append(
            "Your previous interactions with these movies were identified as"
        )
        lines.append(
            "influential in the ranking of this recommendation:"
        )
        lines.append("")
        for entry in influential_items:
            pos = int(entry["position"])
            title = str(entry["title"])
            rating = entry.get("rating")
            if rating is not None:
                lines.append(f"{pos}. {title} (your rating: {rating}/5)")
            else:
                lines.append(f"{pos}. {title}")

    lines.extend(
        [
            "",
            "VERIFICATION: REMOVING THESE INTERACTIONS TOGETHER",
            "",
        ]
    )

    if removed_count == 0:
        lines.append("No interactions were removed, so the recommendation ranking is unchanged.")
    elif removed_count == 1:
        lines.append(
            "We removed this 1 interaction from your history and recalculated"
        )
        lines.append("the recommendation ranking.")
    else:
        lines.append(
            f"We removed these {removed_count} interactions together from your history and"
        )
        lines.append("recalculated the recommendation ranking.")

    lines.extend(
        [
            "",
            f"Original rank: #{original_rank}",
            f"New rank: #{new_rank}",
            "",
        ]
    )

    if original_rank > top_k:
        if exited_top_k:
            lines.append(
                f"This movie started outside your Top-{top_k} list and remains outside Top-{top_k}."
            )
        else:
            lines.append(f"The movie moved into your Top-{top_k} recommendations.")
    elif exited_top_k:
        lines.append(f"The movie is no longer among your Top-{top_k} recommendations.")
    else:
        lines.append(f"The movie remains among your Top-{top_k} recommendations.")

    lines.append(rule)
    return "\n".join(lines)


def _select_target_for_user(
    model: LightGCN,
    graph: Graph,
    cache: UserPerturbationCache,
    candidate_targets: list[int],
    movie_titles: Mapping[int, str],
    m: int,
    top_k: int,
) -> tuple[int, tuple[int, int, int, int, int]]:
    """Score candidate targets for one user and return `(best_item, best_priority_key)`."""
    best_item = int(candidate_targets[0])
    best_key: tuple[int, int, int, int, int] | None = None

    low_interior = max(2, min(5, top_k - 1))
    high_interior = max(low_interior, top_k - 3)

    for target_item in candidate_targets:
        loo_order, _ = explain_recommendation_from_cache(cache, target_item)
        joint = evaluate_joint_removal(
            model,
            graph,
            user=cache.user,
            target_item=target_item,
            ranked_items=loo_order,
            sizes=(m,),
            top_k=top_k,
            cache=cache,
        )[m]
        orig_rank = int(joint["original_rank"])
        exited = int(bool(joint["exited_top_k"]))
        rank_drop = int(joint["rank_drop"])
        removed_ids = [int(x) for x in joint["removed_items"]]
        titles_ok = int(
            _has_known_title(target_item, movie_titles)
            and all(_has_known_title(j, movie_titles) for j in removed_ids)
        )
        interior = int(low_interior <= orig_rank <= high_interior)
        key = (titles_ok, exited, interior, rank_drop, -orig_rank)
        if best_key is None or key > best_key:
            best_key = key
            best_item = int(target_item)

    assert best_key is not None
    return best_item, best_key


def select_demo_case(
    model: LightGCN,
    graph: Graph,
    movie_titles: Mapping[int, str],
    m: int = 3,
    top_k: int = config.TOP_K,
    n_users: int = 50,
    targets_per_user: int = 5,
    seed: int = config.SEED,
) -> tuple[int, int, UserPerturbationCache]:
    """Pick a deterministic example from the benchmark workload on `graph`."""
    workload = select_evaluation_users_and_targets(
        model,
        graph,
        n_users=n_users,
        targets_per_user=targets_per_user,
        top_k=top_k,
        min_history=max(1, min(m, config.MAX_EXPLANATION_SIZE)),
        seed=seed,
    )
    if not workload:
        raise RuntimeError("No eligible users were found for the requested top_k and history size.")

    layer_cache = GraphLayerCache(model, graph)
    best_choice: tuple[int, int, UserPerturbationCache] | None = None
    best_key: tuple[int, int, int, int, int, int, int] | None = None

    for user, targets in workload:
        if not targets:
            continue
        cache = build_user_perturbation_cache(model, graph, user, layer_cache=layer_cache)
        target_item, local_key = _select_target_for_user(
            model, graph, cache, targets, movie_titles=movie_titles, m=m, top_k=top_k
        )
        full_key = (*local_key, -int(user), -int(target_item))
        if best_key is None or full_key > best_key:
            best_key = full_key
            best_choice = (int(user), int(target_item), cache)

    if best_choice is None:
        raise RuntimeError("Could not select a recommendation target from the evaluation workload.")
    return best_choice


def main() -> None:
    default_ckpt = default_checkpoint_path(
        n_layers=config.N_LAYERS,
        emb_dim=config.EMB_DIM,
        dataset="ml-100k",
        model_type="lightgcn",
        fold=config.DEFAULT_FOLD,
        epochs=config.EPOCHS,
    )

    parser = argparse.ArgumentParser(
        description="Generate a human-readable Leave-One-Out (LOO) explanation for MovieLens 100K."
    )
    parser.add_argument(
        "--user",
        type=int,
        default=None,
        help="0-based user ID in [0, 942]. Omit to select an example from the benchmark workload.",
    )
    parser.add_argument(
        "--item",
        type=int,
        default=None,
        help="0-based candidate item ID in [0, 1681]. Omit to select a Top-K item automatically.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="1-based position in --user's Top-K list to explain when --item is omitted.",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=3,
        help="Number of top LOO historical interactions to display and remove together (default: 3).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.TOP_K,
        help=f"Top-K recommendation threshold (default: {config.TOP_K}).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=config.DEFAULT_FOLD,
        help=f"MovieLens 100K official split fold 1..5 (default: {config.DEFAULT_FOLD}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_ckpt,
        help=f"Path to trained LightGCN checkpoint (default: {default_ckpt}).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show dataset split validation log before printing the explanation.",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained LightGCN checkpoint not found at {ckpt_path}. "
            "Provide --checkpoint pointing to an existing checkpoint file."
        )

    if args.verbose:
        train_df, _ = load_movielens_split(config.RAW_DATA_DIR, fold=args.fold)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            train_df, _ = load_movielens_split(config.RAW_DATA_DIR, fold=args.fold)
    graph = Graph.from_dataframe(train_df, N_USERS, N_ITEMS)
    movie_titles = load_movie_titles(config.RAW_DATA_DIR).to_dict()

    torch_model = TorchLightGCN.from_checkpoint(
        ckpt_path,
        n_users=graph.n_users,
        n_items=graph.n_items,
        emb_dim=config.EMB_DIM,
        n_layers=config.N_LAYERS,
    )
    model = torch_model.to_numpy_model()

    cache: UserPerturbationCache | None = None
    if args.user is None and args.item is None:
        if args.rank is not None:
            raise ValueError("--rank requires --user to be specified.")
        user, target_item, cache = select_demo_case(
            model,
            graph,
            movie_titles=movie_titles,
            m=args.m,
            top_k=args.top_k,
        )
    elif args.user is None and args.item is not None:
        raise ValueError("--item requires --user to be specified.")
    else:
        user = int(args.user)
        if not (0 <= user < graph.n_users):
            raise ValueError(f"User ID {user} is outside valid range [0, {graph.n_users - 1}].")
        cache = build_user_perturbation_cache(model, graph, user)
        if args.item is not None:
            target_item = int(args.item)
        else:
            top_items = [
                int(i)
                for i in model.top_k(cache.base_scores, k=args.top_k, candidate_mask=cache.candidate_mask)
            ]
            if not top_items:
                raise RuntimeError(f"User {user} has no remaining candidate items to recommend.")
            if args.rank is not None:
                if not (1 <= args.rank <= len(top_items)):
                    raise ValueError(
                        f"--rank must be between 1 and {len(top_items)} for user {user}, got {args.rank}."
                    )
                target_item = top_items[args.rank - 1]
            else:
                target_item, _ = _select_target_for_user(
                    model,
                    graph,
                    cache,
                    top_items,
                    movie_titles=movie_titles,
                    m=args.m,
                    top_k=args.top_k,
                )

    user_ratings = extract_user_ratings(train_df, user)
    record = build_loo_explanation(
        model,
        graph,
        user=user,
        target_item=target_item,
        movie_titles=movie_titles,
        m=args.m,
        top_k=args.top_k,
        user_ratings=user_ratings,
        cache=cache,
    )
    print(format_human_loo_explanation(record))


if __name__ == "__main__":
    main()
