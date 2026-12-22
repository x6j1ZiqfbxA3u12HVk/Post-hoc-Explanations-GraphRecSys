"""Run the search of Beam+Swap with other goals, to see whether its gain comes from searching jointly
or from judging the sets by the recommended list.

Same model, recommendations, pool size and beam as `run_step1 --stage quality`. Only the rule that
compares two sets changes. It also ranks the single removals, so each goal chooses its own pool.
Beam+Swap itself and the baselines are read from results/step1/cases.csv.

    score              lower score of the recommended item; the list is never used
    competitor         smaller lead over the item at rank K+1 of the full graph, which is the goal
                       of our CoSRec version; the list is never used
    score+exit         as `score`, but a set that pushes the item out of the list always wins
    competitor+exit    as `competitor`, but a set that pushes the item out of the list always wins
    single exit margin no joint search: single removals in screening order

`score` and `competitor` run without pruning and swapping, because both need the exit test. Writes
one row per recommendation and goal, and a summary with 95% bootstrap intervals. The summary also
tests whether effects on the score add up: the score drop after removing three interactions together
against the sum of their three single drops.

    python -m experiments.check_search_goal --checkpoint <file> --cases <csv> --out <folder>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import explanations.leave_one_out as search
from experiments.run_experiment import select_evaluation_users_and_targets
from experiments.run_step1 import FULL, LOO, MAX_M, TOP_K, eq3_order, load, summarise
from explanations import ScoreTermsCache, build_user_perturbation_cache, evaluate_joint_removal
from models.lowrank_perturbation import GraphLayerCache

SIZES = range(1, MAX_M + 1)
FROM_FILE = (FULL, LOO, "Score Terms", "CoSRec")


def make_goals(competitor: int, exact):
    """Replacements for the function that returns (rank, exit margin) of every tested set."""

    def blind(value):  # rank 1 for every set, so the search never sees an exit
        return lambda mat, t, k, others: (np.ones(len(mat), dtype=np.int64), value(mat, t))

    def with_exit(value):
        return lambda mat, t, k, others: (exact(mat, t, k, others)[0], value(mat, t))

    score = lambda mat, t: mat[:, t]
    lead = lambda mat, t: mat[:, t] - mat[:, competitor]
    return {
        "score": (blind(score), {"swap_rounds": 0}),
        "competitor": (blind(lead), {"swap_rounds": 0}),
        "score+exit": (with_exit(score), {}),
        "competitor+exit": (with_exit(lead), {}),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=Path("results/step1/cases.csv"))
    p.add_argument("--out", type=Path, default=Path("results/search_goal_check"))
    p.add_argument("--n-users", type=int, default=100)
    p.add_argument("--n-boot", type=int, default=10_000)
    args = p.parse_args()

    _, model, graph, _ = load(args.checkpoint)
    workload = select_evaluation_users_and_targets(model, graph, args.n_users, 5, top_k=TOP_K)
    score_cache, layer_cache = ScoreTermsCache(model, graph), GraphLayerCache(model, graph)
    exact = search._batch_rank_margin_from_matrix

    keys, original, ranks, rows, drops = [], [], {}, [], []
    for user, targets in workload:
        cache = build_user_perturbation_cache(model, graph, user, layer_cache=layer_cache)
        history, base = cache.history, cache.base_scores
        competitor = int(model.top_k(base, k=TOP_K + 1, candidate_mask=cache.candidate_mask)[TOP_K])
        for item in targets:
            others = cache.candidate_ids[cache.candidate_ids != item]
            single = search._search_keys(*exact(cache.perturbed_scores, item, TOP_K, others), TOP_K)
            by_margin = sorted(range(len(history)), key=lambda i: (single[i], -int(history[i])), reverse=True)
            orders = {"single exit margin": history[by_margin]}
            for name, (goal, options) in make_goals(competitor, exact).items():
                with patch.object(search, "_batch_rank_margin_from_matrix", goal):
                    orders[name] = search.explain_counterfactual_search(
                        model, graph, user, item, max_steps=MAX_M, top_k=TOP_K, cache=cache,
                        eq3_order=eq3_order(score_cache, user, item), **options,
                    )
            for name, order in orders.items():
                joint = evaluate_joint_removal(model, graph, user, item, order, sizes=SIZES, top_k=TOP_K, cache=cache)
                new_ranks = [int(joint[m]["new_rank"]) for m in SIZES]
                ranks.setdefault(name, []).append(new_ranks)
                rows.append([user, item, int(joint[1]["original_rank"]), name, *new_ranks,
                             " ".join(str(int(x)) for x in order[:MAX_M])])

            single_drops = base[item] - cache.perturbed_scores[:, item]
            top3 = np.argsort(-single_drops, kind="stable")[:3]
            joint_drop = base[item] - cache.get_subset_scores(model, graph, history[top3])[item]
            drops.append((float(single_drops[top3].sum()), float(joint_drop)))
            keys.append((user, item))
            original.append(int(joint[1]["original_rank"]))

    # Beam+Swap and the baselines on the same recommendations, from the stored results.
    stored = {}
    with args.cases.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            stored[r["method"], int(r["user"]), int(r["item"])] = [int(r[f"rank_m{m}"]) for m in SIZES]
    arrays = {name: np.asarray([stored[name, u, i] for u, i in keys]) for name in FROM_FILE}
    arrays |= {name: np.asarray(r) for name, r in ranks.items()}
    overall, paired, _ = summarise(arrays, np.asarray(original), np.asarray([u for u, _ in keys]), args.n_boot)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "original_rank", "goal", *[f"rank_m{m}" for m in SIZES], "removed_items_in_order"])
        writer.writerows(rows)
    a = np.asarray(drops)
    payload = {
        "n_cases": len(keys),
        "overall": overall,
        "beam_swap_minus_other": paired,
        "score_drop_of_three_removals": {
            "mean_sum_of_single_drops": float(a[:, 0].mean()),
            "mean_joint_drop": float(a[:, 1].mean()),
            "correlation": float(np.corrcoef(a.T)[0, 1]),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, v in overall.items():
        e, d = v["exit@10"], paired.get(name, {}).get("exit@10")
        lead = "" if d is None else f" | Beam+Swap is {100 * d['mean']:.1f} points ahead [{100 * d['ci_low']:.1f}, {100 * d['ci_high']:.1f}]"
        print(f"{name:20s} exit@10 {100 * e['mean']:.1f} [{100 * e['ci_low']:.1f}, {100 * e['ci_high']:.1f}], "
              f"failure {100 * (1 - v['success']['mean']):.1f}, size {v['m_star_penalised']['mean']:.2f}{lead}")
    print("score drop of three removals:", payload["score_drop_of_three_removals"])


if __name__ == "__main__":
    main()
