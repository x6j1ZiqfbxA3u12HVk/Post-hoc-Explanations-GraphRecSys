"""Sensitivity of Beam+Swap to its search settings, on the cases of the main comparison.

Varies one setting at a time around the defaults (n_r = 18 best single removals, n_s = 8 largest
score terms, beam width B = 3) and reruns only the search, on the same users, items and model as
`run_step1 --stage quality`. All variants are timed on every case in the same loop, so slow
periods of the machine affect them equally. Each variant starts from a fresh copy of the
user's cache, so no variant reuses sets scored by another. "Beam" and "Beam+Prune" give the time pruning adds.

Note: the code never uses a pool of fewer than M + 4 best single removals (14 for M = 10),
so n_r = 14 is the smallest pool that can be tested.

Usage:
    python -m experiments.run_sensitivity               # writes results/step1/sensitivity
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import config
from experiments import run_step1 as s1
from experiments.run_experiment import select_evaluation_users_and_targets
from explanations import (
    ScoreTermsCache,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_counterfactual_search,
)
from models.lowrank_perturbation import GraphLayerCache
from training.train import default_checkpoint_path

DEFAULT = "Default (n_r=18, n_s=8, B=3)"
VARIANTS: dict[str, dict[str, object]] = {
    DEFAULT: {},
    "n_r=14": {"pool_size": 14},
    "n_r=26": {"pool_size": 26},
    "n_s=0": {"eq3_extra": 0},
    "n_s=16": {"eq3_extra": 16},
    "B=1": {"beam_width": 1},
    "B=5": {"beam_width": 5},
    "Beam only": {"prune": False, "swap_rounds": 0},
    "Beam+Prune": {"swap_rounds": 0},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-users", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint_path())
    parser.add_argument("--out", type=Path, default=Path("results/step1/sensitivity"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    _, model, graph, _ = s1.load(args.checkpoint)
    workload = select_evaluation_users_and_targets(model, graph, args.n_users, 5, top_k=s1.TOP_K)
    score_cache, layer_cache = ScoreTermsCache(model, graph), GraphLayerCache(model, graph)
    sizes = range(1, s1.MAX_M + 1)
    ranks = {name: [] for name in VARIANTS}
    times = {name: [] for name in VARIANTS}
    n_sets = {name: [] for name in VARIANTS}
    original, users, rows = [], [], []
    t0 = time.perf_counter()
    for n_done, (user, targets) in enumerate(workload, start=1):
        cache = build_user_perturbation_cache(model, graph, user, layer_cache=layer_cache)
        for item in targets:
            eq3 = s1.eq3_order(score_cache, user, item)
            for name, options in VARIANTS.items():
                fork = cache.fork()  # no reuse of sets scored by another variant or item
                start = time.perf_counter()
                order = explain_counterfactual_search(
                    model, graph, user, item, max_steps=s1.MAX_M, top_k=s1.TOP_K, cache=fork, eq3_order=eq3,
                    **options,
                )
                times[name].append(time.perf_counter() - start)
                n_sets[name].append(fork.n_subset_evals)
                joint = evaluate_joint_removal(
                    model, graph, user, item, order, sizes=sizes, top_k=s1.TOP_K, cache=cache
                )
                new_ranks = [int(joint[m]["new_rank"]) for m in sizes]
                ranks[name].append(new_ranks)
                rows.append([user, item, joint[1]["original_rank"], name, *new_ranks,
                             " ".join(str(int(x)) for x in order[: s1.MAX_M])])
            users.append(user)
            original.append(int(joint[1]["original_rank"]))
        if n_done % 10 == 0 or n_done == len(workload):
            print(f"[sensitivity] {n_done}/{len(workload)} users in {time.perf_counter() - t0:.0f}s", flush=True)

    with (args.out / "cases.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "original_rank", "variant", *[f"rank_m{m}" for m in sizes],
                         "removed_items_in_order"])
        writer.writerows(rows)

    # summarise() compares every variant with the entry named s1.FULL.
    arrays = {(s1.FULL if n == DEFAULT else n): np.asarray(r) for n, r in ranks.items()}
    overall, paired, _ = s1.summarise(arrays, np.asarray(original), np.asarray(users), args.n_boot)
    overall = {(DEFAULT if n == s1.FULL else n): v for n, v in overall.items()}
    payload = {
        "setup": {
            "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            "top_k": s1.TOP_K,
            "n_users": len(workload),
            "n_cases": len(original),
            "seed": config.SEED,
            "variants": {n: v for n, v in VARIANTS.items()},
            "note": "pool never smaller than M + 4 = 14 best single removals",
            "timing": "one CPU process, all variants timed on each case in turn, each with a fresh cache",
        },
        "overall": overall,
        "default_minus_other": paired,
        "time_ms": {
            n: {"mean": 1000 * float(np.mean(t)), "median": 1000 * float(np.median(t))} for n, t in times.items()
        },
        "sets_scored": {
            n: {"mean": float(np.mean(v)), "median": float(np.median(v)), "max": int(np.max(v))}
            for n, v in n_sets.items()
        },
    }
    (args.out / "sensitivity.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"[sensitivity] wrote {args.out / 'sensitivity.json'}", flush=True)


if __name__ == "__main__":
    main()
