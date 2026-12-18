"""Leave-one-out explanations and the joint-deletion test.

`explain_recommendation` ("Leave-One-Out") removes each j in N_u on its own and orders N_u by
rank drop Delta r_j = r_{-j}(u, i) - r_G(u, i) over the fixed candidate set I_u = I \\ N_u,
breaking ties by score decrease and then by ascending item ID. One sweep of |N_u| perturbations
per user is cached and reused for every target item of that user.

`explain_counterfactual_search` ("Leave-One-Out (Beam+Swap)") searches over joint removals,
which matters because degree renormalisation makes the effect of several deletions non-additive.

`evaluate_joint_removal` scores the prefixes S_m = ranking[:m] of any method's ordering, and
`format_explanation` renders an explanation with item titles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache, UserDeltaEngine


@dataclass
class UserPerturbationCache:
    """Reusable single-edge and multi-edge subset perturbation scores for one user."""

    user: int
    history: np.ndarray          # (|N_u|,) sorted item IDs
    candidate_mask: np.ndarray   # (|I|,) boolean mask of I_u = I \ N_u
    candidate_ids: np.ndarray    # (|I_u|,) sorted item IDs
    base_scores: np.ndarray      # (|I|,) scores on G
    perturbed_scores: np.ndarray # (|N_u|, |I|), row k = scores on G_{-history[k]}
    subset_scores: dict[frozenset[int], np.ndarray] = field(default_factory=dict)
    engine: UserDeltaEngine | None = None  # exact float64 low-rank scorer
    n_subset_evals: int = 0                 # number of G_{-S} scorings performed

    def _score_subsets(self, model: LightGCN, graph: Graph, subsets: Sequence[Iterable[int]]) -> np.ndarray:
        self.n_subset_evals += len(subsets)
        if self.engine is not None and self.engine.graph is graph:
            return self.engine.scores_batch(subsets)
        return model.scores_without_edges_batch(graph, self.user, subsets)

    def fork(self) -> "UserPerturbationCache":
        """Copy that shares the engine and single-edge sweep but starts a fresh subset memo.

        Timed methods each run on their own fork so that one method's memoised subsets do not
        reduce another method's measured runtime.
        """
        base_memo = {frozenset(): self.base_scores}
        for idx, j in enumerate(self.history[: self.perturbed_scores.shape[0]]):
            base_memo[frozenset((int(j),))] = self.perturbed_scores[idx]
        return UserPerturbationCache(
            user=self.user,
            history=self.history,
            candidate_mask=self.candidate_mask,
            candidate_ids=self.candidate_ids,
            base_scores=self.base_scores,
            perturbed_scores=self.perturbed_scores,
            subset_scores=base_memo,
            engine=self.engine,
        )

    def warm_subsets(
        self,
        model: LightGCN,
        graph: Graph,
        subsets: Sequence[Iterable[int]],
    ) -> None:
        """Score all uncached subsets in one batched call and store them in `subset_scores`."""
        missing_keys: list[frozenset[int]] = []
        seen_new: set[frozenset[int]] = set()
        for sub in subsets:
            key = frozenset(int(x) for x in sub)
            if key not in self.subset_scores and key not in seen_new:
                missing_keys.append(key)
                seen_new.add(key)
        if not missing_keys:
            return
        batch_scores = self._score_subsets(model, graph, missing_keys)
        for key, row_scores in zip(missing_keys, batch_scores):
            self.subset_scores[key] = row_scores

    def get_subset_scores(
        self,
        model: LightGCN,
        graph: Graph,
        removed_items: Iterable[int],
    ) -> np.ndarray:
        """Return memoised item scores for `user` on G \\ {(user, j) : j in removed_items}."""
        key = frozenset(int(x) for x in removed_items)
        cached = self.subset_scores.get(key)
        if cached is not None:
            return cached
        scores = self._score_subsets(model, graph, [key])[0]
        self.subset_scores[key] = scores
        return scores


def build_user_perturbation_cache(
    model: LightGCN,
    graph: Graph,
    user: int,
    base_scores: np.ndarray | None = None,
    layer_cache: GraphLayerCache | None = None,
    exact: bool = True,
    sweep: bool = True,
) -> UserPerturbationCache:
    """Score G_{-j} for every j in N_u for one user.

    With `exact=True` scores come from the float64 low-rank engine (`UserDeltaEngine`);
    otherwise from `LightGCN.scores_without_edges_batch`. With `sweep=False` (exact engine
    only) the single-edge sweep is skipped, `perturbed_scores` is empty, and Krylov bases are
    built lazily for the items a search actually removes.
    """
    user = int(user)
    history = graph.user_items(user)
    candidate_mask = graph.candidate_mask(user)
    candidate_ids = np.flatnonzero(candidate_mask)
    engine: UserDeltaEngine | None = None
    if exact:
        engine = UserDeltaEngine(
            model, graph, user, layer_cache=layer_cache, basis_items=history if sweep else None
        )
    scores_g = (
        (engine.base_scores if engine is not None else model.scores(graph, user))
        if base_scores is None
        else np.asarray(base_scores, dtype=np.float64)
    )

    single_subsets = [[int(hist_item)] for hist_item in history] if (sweep or engine is None) else []
    perturbed = (
        engine.scores_batch(single_subsets)
        if engine is not None
        else model.scores_without_edges_batch(graph, user, single_subsets)
    )
    subset_scores: dict[frozenset[int], np.ndarray] = {frozenset(): scores_g}
    for idx, sub in enumerate(single_subsets):
        subset_scores[frozenset(sub)] = perturbed[idx]

    return UserPerturbationCache(
        user=user,
        history=history,
        candidate_mask=candidate_mask,
        candidate_ids=candidate_ids,
        base_scores=scores_g,
        perturbed_scores=perturbed,
        subset_scores=subset_scores,
        engine=engine,
        n_subset_evals=len(single_subsets),
    )


def _vectorised_ranks_from_matrix(
    score_matrix: np.ndarray,
    target_item: int,
    candidate_ids: np.ndarray,
) -> np.ndarray:
    """1-based rank of `target_item` among candidates for each row; ties go to the lower item ID."""
    cand_scores = score_matrix[:, candidate_ids]
    target_scores = score_matrix[:, target_item][:, None]
    higher = np.sum(cand_scores > target_scores, axis=1)
    smaller_mask = (candidate_ids < int(target_item))[None, :]
    tied_smaller = np.sum((cand_scores == target_scores) & smaller_mask, axis=1)
    return 1 + higher + tied_smaller


def explain_recommendation_from_cache(
    cache: UserPerturbationCache,
    target_item: int,
) -> tuple[np.ndarray, list[dict[str, float | int]]]:
    """Order N_u by descending single-edge rank drop, then score decrease, then ascending ID."""
    target_item = int(target_item)
    if not cache.candidate_mask[target_item]:
        raise ValueError(
            f"Target item {target_item} is in user {cache.user}'s training history N_u."
        )

    if len(cache.history) == 0:
        return np.empty(0, dtype=np.int64), []

    original_rank = LightGCN.rank(cache.base_scores, target_item, cache.candidate_mask)
    original_score = float(cache.base_scores[target_item])

    new_ranks = _vectorised_ranks_from_matrix(
        cache.perturbed_scores, target_item, cache.candidate_ids
    )
    target_scores = cache.perturbed_scores[:, target_item]
    rank_drops = new_ranks - original_rank
    score_drops = original_score - target_scores

    order = np.lexsort((cache.history, -score_drops, -rank_drops))
    ranked_items = cache.history[order].astype(np.int64, copy=False)

    details: list[dict[str, float | int]] = [
        {
            "item_id": int(cache.history[k]),
            "original_rank": int(original_rank),
            "new_rank": int(new_ranks[k]),
            "rank_drop": int(rank_drops[k]),
            "original_score": original_score,
            "new_score": float(target_scores[k]),
            "score_drop": float(score_drops[k]),
        }
        for k in order
    ]
    return ranked_items, details


def explain_recommendation(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    cache: UserPerturbationCache | None = None,
) -> np.ndarray:
    """Return user's historical items N_u ordered by leave-one-out rank drop."""
    active_cache = cache if cache is not None else build_user_perturbation_cache(model, graph, user)
    ranked_items, _ = explain_recommendation_from_cache(active_cache, target_item)
    return ranked_items


def explain_recommendation_details(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    cache: UserPerturbationCache | None = None,
) -> list[dict[str, float | int]]:
    """Return full diagnostic records for every historical item j in N_u in leave-one-out order."""
    active_cache = cache if cache is not None else build_user_perturbation_cache(model, graph, user)
    _, details = explain_recommendation_from_cache(active_cache, target_item)
    return details


def _batch_rank_margin(
    cache: UserPerturbationCache,
    model: LightGCN,
    graph: Graph,
    subsets: Sequence[Sequence[int]],
    target_item: int,
    top_k: int,
    other_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank of `target_item` and Top-K exit margin on G_{-S} for every S."""
    cache.warm_subsets(model, graph, subsets)
    mat = np.stack([cache.subset_scores[frozenset(int(x) for x in s)] for s in subsets])
    return _batch_rank_margin_from_matrix(mat, target_item, top_k, other_ids)


def _search_keys(ranks: np.ndarray, margins: np.ndarray, top_k: int) -> list[tuple[int, int, float]]:
    """Lexicographic objective (exited, post-exit rank, -exit margin); larger is better."""
    return [
        (int(r > top_k), int(r) if r > top_k else 0, -float(mg))
        for r, mg in zip(ranks.tolist(), margins.tolist())
    ]


def explain_counterfactual_search(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    max_steps: int = 10,
    top_k: int = 20,
    cache: UserPerturbationCache | None = None,
    eq3_order: np.ndarray | None = None,
    pool_size: int = 18,
    eq3_extra: int = 8,
    beam_width: int = 3,
    beam_depth: int = 5,
    swap_rounds: int = 3,
    fill: str = "greedy",
    prune: bool = True,
    screen_scores: np.ndarray | None = None,
    screen_top_p: int | None = None,
    stats: dict[str, int] | None = None,
) -> np.ndarray:
    """Counterfactual search over joint removals from N_u ("Leave-One-Out (Beam+Swap)").

    Uses only the frozen model, the training graph G and the user's history N_u.

    1. Screen: order N_u by the single-edge key (exits Top-K, post-exit rank, -exit margin).
       The pool is the top `pool_size` items of this order plus the top `eq3_extra` Eq. 3
       contributors.
    2. Beam search over the pool (width `beam_width` up to depth `beam_depth`, then width 1),
       maximising the same key. Sets reached by different paths are deduplicated, and all
       candidate sets of one depth are scored in a single batched call.
    3. Backward pruning: once the target exits, drop items while the exit is kept, giving a
       1-minimal set S* that is placed first in the ordering. Skipped with `prune=False`
       (ablation).
    4. Fill to `max_steps`. `fill="greedy"` adds the pool item with the best key. `fill="verify"`
       appends pool items in screening order, checks all prefixes in one call and falls back
       to greedy from the first prefix that re-enters Top-K.
    5. If no exit was reached, up to `swap_rounds` rounds of 1-swap (s in S, j in pool \\ S),
       keeping the best strict improvement.

    Optional pre-screen: with `screen_scores` aligned to `cache.history` (for example the Eq. 3
    margin against the boundary item), only the top `screen_top_p` items are scored exactly.
    Combine with `build_user_perturbation_cache(..., sweep=False)` to skip the full sweep.

    Returns all of N_u: the search result first, then the rest in screening order.
    """
    active_cache = cache if cache is not None else build_user_perturbation_cache(model, graph, user)
    target_item = int(target_item)
    top_k = int(top_k)
    if not active_cache.candidate_mask[target_item]:
        raise ValueError(
            f"Target item {target_item} is in user {active_cache.user}'s training history N_u."
        )
    history = active_cache.history
    n_hist = len(history)
    if n_hist <= 1:
        return history.copy()
    steps = min(int(max_steps), n_hist)

    cand_ids = active_cache.candidate_ids
    other_ids = cand_ids[cand_ids != target_item]

    def evaluate(subsets: Sequence[Sequence[int]]) -> list[tuple[int, int, float]]:
        if stats is not None:
            stats["evaluated_sets"] = stats.get("evaluated_sets", 0) + len(subsets)
            stats["batched_calls"] = stats.get("batched_calls", 0) + 1
        ranks, margins = _batch_rank_margin(
            active_cache, model, graph, subsets, target_item, top_k, other_ids
        )
        return _search_keys(ranks, margins, top_k)

    # 1. Screen.
    screened_out: list[int] = []
    verify = history
    if screen_scores is not None and screen_top_p is not None and int(screen_top_p) < n_hist:
        sc = np.asarray(screen_scores, dtype=np.float64)
        sc_order = np.lexsort((history, -sc))
        verify = history[np.sort(sc_order[: int(screen_top_p)])]
        screened_out = [int(history[i]) for i in sc_order[int(screen_top_p) :]]
    if active_cache.perturbed_scores.shape[0] == n_hist and len(verify) == n_hist:
        single_keys = _search_keys(
            *_batch_rank_margin_from_matrix(active_cache.perturbed_scores, target_item, top_k, other_ids),
            top_k,
        )
    else:  # lazy cache or pre-screened history
        single_keys = evaluate([(int(j),) for j in verify])
    n_ver = len(verify)
    stage1_idx = sorted(range(n_ver), key=lambda i: (single_keys[i], -int(verify[i])), reverse=True)
    stage1_ordered = [int(verify[i]) for i in stage1_idx] + screened_out
    key_of_single = {int(verify[i]): single_keys[i] for i in range(n_ver)}

    if eq3_order is None:
        _, eq3_hist, eq3_terms = model.score_terms(graph, int(user), target_item)
        eq3_order = eq3_hist[np.lexsort((eq3_hist, -eq3_terms))]
    pool: list[int] = stage1_ordered[: min(max(int(pool_size), steps + 4), n_ver)]
    in_pool = set(pool)
    for j in eq3_order[: max(int(eq3_extra), 0)]:
        if int(j) not in in_pool and int(j) in key_of_single:
            pool.append(int(j))
            in_pool.add(int(j))

    # 2. Beam search.
    beam: list[tuple[tuple[int, int, float], tuple[int, ...]]] = sorted(
        ((key_of_single[j], (j,)) for j in pool), key=lambda kv: (kv[0], -kv[1][0]), reverse=True
    )[: max(int(beam_width), 1)]
    best_key, best_seq = beam[0]
    depth = 1
    while best_key[0] == 0 and depth < steps:
        trial: dict[frozenset[int], tuple[int, ...]] = {}
        for _, seq in beam:
            seq_set = set(seq)
            for j in pool:
                if j not in seq_set:
                    new_seq = seq + (j,)
                    trial.setdefault(frozenset(new_seq), new_seq)
        if not trial:
            break
        seqs = list(trial.values())
        keys = evaluate(seqs)
        order = sorted(range(len(seqs)), key=lambda i: (keys[i], tuple(-x for x in seqs[i])), reverse=True)
        next_width = int(beam_width) if depth + 1 < int(beam_depth) else 1
        beam = [(keys[i], seqs[i]) for i in order[: max(next_width, 1)]]
        best_key, best_seq = beam[0]
        depth += 1

    selected = list(best_seq)
    exited = best_key[0] == 1

    # 3. Backward pruning.
    if prune and exited and len(selected) > 1:
        improved = True
        while improved and len(selected) > 1:
            improved = False
            reduced = [selected[:i] + selected[i + 1 :] for i in range(len(selected))]
            red_keys = evaluate(reduced)
            ok = [(red_keys[i], -i) for i in range(len(reduced)) if red_keys[i][0] == 1]
            if ok:
                _, neg_i = max(ok)
                selected.pop(-neg_i)
                improved = True

    # 4. Fill remaining steps.
    if len(selected) < steps:
        if exited and fill == "verify":
            chosen = set(selected)
            proposal = selected + [j for j in pool if j not in chosen][: steps - len(selected)]
            prefixes = [proposal[:m] for m in range(len(selected) + 1, len(proposal) + 1)]
            pre_keys = evaluate(prefixes) if prefixes else []
            n_ok = 0
            for key in pre_keys:
                if key[0] != 1:
                    break
                n_ok += 1
            selected = proposal[: len(selected) + n_ok]
        while len(selected) < steps:
            chosen = set(selected)
            rest = [j for j in pool if j not in chosen]
            if not rest:
                break
            seqs = [selected + [j] for j in rest]
            keys = evaluate(seqs)
            best_i = max(range(len(seqs)), key=lambda i: (keys[i], -rest[i]))
            selected.append(rest[best_i])

    # 5. 1-swap refinement.
    if not exited and swap_rounds > 0 and len(selected) == steps:
        cur_key = evaluate([selected])[0]
        for _ in range(int(swap_rounds)):
            if cur_key[0] == 1:
                break
            chosen = set(selected)
            outside = [j for j in pool if j not in chosen]
            seqs = [
                selected[:p] + [j] + selected[p + 1 :]
                for p in range(len(selected))
                for j in outside
            ]
            if not seqs:
                break
            keys = evaluate(seqs)
            best_i = max(range(len(seqs)), key=lambda i: keys[i])
            if keys[best_i] <= cur_key:
                break
            cur_key, selected = keys[best_i], seqs[best_i]

    chosen_set = set(selected)
    tail = [j for j in stage1_ordered if j not in chosen_set]
    return np.asarray(selected + tail, dtype=np.int64)


def _batch_rank_margin_from_matrix(
    mat: np.ndarray, target_item: int, top_k: int, other_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    t_scores = mat[:, target_item]
    others = mat[:, other_ids]
    ranks = (
        1
        + np.sum(others > t_scores[:, None], axis=1)
        + np.sum((others == t_scores[:, None]) & (other_ids < target_item)[None, :], axis=1)
    )
    k_pos = min(int(top_k), others.shape[1])
    kth = np.partition(others, -k_pos, axis=1)[:, -k_pos]
    return ranks, t_scores - kth


def evaluate_joint_removal(
    model: LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    ranked_items: Sequence[int] | np.ndarray,
    sizes: Sequence[int] = (1, 2, 3, 5, 10),
    top_k: int = 20,
    base_scores: np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
    cache: UserPerturbationCache | None = None,
) -> dict[int, dict[str, object]]:
    """Remove S_m = ranked_items[:m] jointly for each m and record the rank and score change."""
    user = int(user)
    target_item = int(target_item)
    cand_mask = (
        cache.candidate_mask
        if (cache is not None and cache.user == user)
        else (graph.candidate_mask(user) if candidate_mask is None else candidate_mask)
    )
    if not cand_mask[target_item]:
        raise ValueError(f"Target item {target_item} must belong to candidate set I_u.")

    scores_g = (
        cache.base_scores
        if (cache is not None and cache.user == user and base_scores is None)
        else (model.scores(graph, user) if base_scores is None else base_scores)
    )
    original_rank = LightGCN.rank(scores_g, target_item, cand_mask)
    original_score = float(scores_g[target_item])

    ordered = np.asarray(ranked_items, dtype=np.int64)
    if cache is not None and cache.user == user:
        prefixes = [
            ordered[: min(int(m), len(ordered))]
            for m in sizes
            if min(int(m), len(ordered)) > 0
        ]
        cache.warm_subsets(model, graph, prefixes)

    computed_by_eff_m: dict[int, tuple[int, float]] = {}
    results: dict[int, dict[str, object]] = {}

    for m in sizes:
        m_int = int(m)
        eff_m = min(m_int, len(ordered))
        selected = ordered[:eff_m]

        if eff_m not in computed_by_eff_m:
            if eff_m == 0:
                new_scores = scores_g
            elif cache is not None and cache.user == user:
                new_scores = cache.get_subset_scores(model, graph, selected)
            else:
                new_scores = model.scores_without_edges(graph, user, selected)

            new_rank = LightGCN.rank(new_scores, target_item, cand_mask)
            new_score = float(new_scores[target_item])
            computed_by_eff_m[eff_m] = (new_rank, new_score)
        else:
            new_rank, new_score = computed_by_eff_m[eff_m]

        results[m_int] = {
            "user": user,
            "target_item": target_item,
            "m": m_int,
            "removed_count": eff_m,
            "removed_items": [int(x) for x in selected],
            "original_rank": int(original_rank),
            "new_rank": int(new_rank),
            "rank_drop": int(new_rank - original_rank),
            "exited_top_k": bool(new_rank > top_k),
            "original_score": original_score,
            "new_score": float(new_score),
            "score_drop": float(original_score - new_score),
        }

    return results


def format_explanation(
    target_item: int,
    selected_items: Sequence[int],
    movie_titles: Mapping[int, str],
    original_rank: int | None = None,
    new_rank: int | None = None,
    top_k: int = 20,
) -> str:
    """Render an explanation sentence using item titles."""
    target_title = str(movie_titles.get(int(target_item), f"Item #{target_item}"))
    past_titles = [f'"{movie_titles.get(int(j), f"Item #{j}")}"' for j in selected_items]

    if not past_titles:
        sentence = f'"{target_title}" is recommended to you (no historical items selected).'
    elif len(past_titles) == 1:
        sentence = f'"{target_title}" is recommended to you because you interacted with {past_titles[0]}.'
    else:
        joined = ", ".join(past_titles[:-1]) + f", and {past_titles[-1]}"
        sentence = f'"{target_title}" is recommended to you because you interacted with {joined}.'

    if original_rank is not None and new_rank is not None:
        status = f"exits Top-{top_k}" if new_rank > top_k else f"stays in Top-{top_k}"
        sentence += f" [Rank: {original_rank} -> {new_rank} (+{new_rank - original_rank}), {status}]"
    return sentence
