"""Component ablation, confidence intervals, per-rank results and efficiency on MovieLens 100K.

Uses the cached LightGCN checkpoint (never trains) and writes to its own folder, so the tables
of `experiments.run_experiment` are left untouched. Beam+Swap runs in its sequential, exact form.

Stages
    quality  deletion test for every method and ablation variant; saves every case
    timing   wall time per explanation and number of removal sets scored (run on an idle machine)
    memory   peak extra process memory per method, each in a fresh process

Usage:
    python -m experiments.run_step1 --stage quality --n-users 100
    python -m experiments.run_step1 --stage quality --top-k 10   # writes to results/step1/k10
    python -m experiments.run_step1 --stage timing
    python -m experiments.run_step1 --stage memory
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import config
from data.movielens100k import N_ITEMS, N_USERS, load_movielens_split
from evaluation.metrics import build_user_item_dict, evaluate_recommendations
from experiments.run_experiment import select_evaluation_users_and_targets
from explanations import (
    CoSRecContext,
    GNNExplainerContext,
    ScoreTermsCache,
    build_user_perturbation_cache,
    evaluate_joint_removal,
    explain_counterfactual_search,
    explain_embedding_similarity,
    explain_random,
    explain_recommendation_from_cache,
)
from models.lightgcn import Graph, LightGCN
from models.lowrank_perturbation import GraphLayerCache
from models.torch_lightgcn import TorchLightGCN
from training.train import default_checkpoint_path

FULL = "Beam+Swap (full)"
LOO = "Leave-One-Out"
SEARCH_VARIANTS: dict[str, dict[str, object]] = {
    "Beam": {"prune": False, "swap_rounds": 0},
    "Beam+Prune": {"swap_rounds": 0},
    FULL: {},
    "Full without score-term pool": {"eq3_extra": 0},
}
BASELINES = ("CoSRec", "Score Terms", "GNNExplainer", "Embedding Similarity", "Random")
METHODS = (LOO, *SEARCH_VARIANTS, *BASELINES)
TIMED = (LOO, FULL, *BASELINES)
MAX_M = config.MAX_EXPLANATION_SIZE
TOP_K = config.TOP_K
COSREC_STEPS, GNN_STEPS = 20, 25


def load(ckpt: Path):
    with contextlib.redirect_stdout(io.StringIO()):
        train_df, test_df = load_movielens_split(config.RAW_DATA_DIR, fold=1)
    graph = Graph.from_dataframe(train_df, N_USERS, N_ITEMS)
    torch_model = TorchLightGCN.from_checkpoint(
        ckpt, n_users=N_USERS, n_items=N_ITEMS, emb_dim=config.EMB_DIM, n_layers=config.N_LAYERS
    )
    return torch_model, torch_model.to_numpy_model(), graph, build_user_item_dict(test_df)


def boundary_triples(model: LightGCN, graph: Graph, workload):
    """(user, target, item at rank K+1), the input CoSRec needs."""
    users_emb, items_emb = model.final_embeddings(graph)
    triples = []
    for user, targets in workload:
        top = model.top_k(items_emb @ users_emb[user], k=TOP_K + 1, candidate_mask=graph.candidate_mask(user))
        boundary = int(top[TOP_K]) if len(top) > TOP_K else None
        triples += [(user, int(i), boundary) for i in targets]
    return triples


def eq3_order(score_cache: ScoreTermsCache, user: int, item: int) -> np.ndarray:
    hist, terms = score_cache.contributions(user, item)
    return hist[np.lexsort((hist, -terms))].astype(np.int64, copy=False)


# ---------------------------------------------------------------- statistics
def bootstrap_weights(users: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Case weights per resample. Whole users are drawn, as cases of one user are dependent."""
    uniq, inverse = np.unique(users, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot)
    weights = counts[:, inverse].astype(np.float64)
    return weights / weights.sum(axis=1, keepdims=True)


def mean_ci(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    low, high = np.percentile(weights @ values, [2.5, 97.5])
    return {
        "mean": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "std": float(values.std(ddof=1)),
    }


def summarise(ranks: dict[str, np.ndarray], original: np.ndarray, users: np.ndarray, n_boot: int):
    weights = bootstrap_weights(users, n_boot, config.SEED)
    per_case = {}
    for name, r in ranks.items():
        exits = r > TOP_K
        success = exits.any(axis=1)
        per_case[name] = {
            **{f"exit@{m}": exits[:, m - 1].astype(float) for m in config.EXPLANATION_SIZES},
            **{f"drop@{m}": (r[:, m - 1] - original).astype(float) for m in config.EXPLANATION_SIZES},
            "success": success.astype(float),
            "m_star_penalised": np.where(success, exits.argmax(axis=1) + 1, MAX_M + 1).astype(float),
        }
    overall = {
        name: {metric: mean_ci(v, weights) for metric, v in cols.items()} for name, cols in per_case.items()
    }
    # Paired differences, full method minus the other, on the same cases.
    paired = {
        name: {
            metric: mean_ci(per_case[FULL][metric] - v, weights)
            | {
                "full_better": int(np.sum(per_case[FULL][metric] > v)),
                "other_better": int(np.sum(per_case[FULL][metric] < v)),
            }
            for metric, v in cols.items()
        }
        for name, cols in per_case.items()
        if name != FULL
    }
    by_rank = {}
    for rank in sorted(set(original.tolist())):
        mask = original == rank  # one case per user at each rank
        w = bootstrap_weights(users[mask], n_boot, config.SEED)
        by_rank[int(rank)] = {
            name: {metric: mean_ci(cols[metric][mask], w) for metric in ("exit@5", "exit@10", "success", "drop@10")}
            | {"n_cases": int(mask.sum())}
            for name, cols in per_case.items()
        }
    return overall, paired, by_rank


# ------------------------------------------------------------------- quality
def run_quality(args, out: Path) -> None:
    torch_model, model, graph, test_items = load(args.checkpoint)
    accuracy = evaluate_recommendations(model, graph, test_items, k=TOP_K)
    workload = select_evaluation_users_and_targets(model, graph, args.n_users, 5, top_k=TOP_K)
    triples = boundary_triples(model, graph, workload)
    pairs = [(u, i) for u, i, _ in triples]
    print(f"[quality] {len(workload)} users, {len(pairs)} cases", flush=True)

    cosrec = dict(zip(pairs, CoSRecContext(torch_model, graph).explain_batch(triples, epochs=COSREC_STEPS)))
    print("[quality] CoSRec done", flush=True)
    gnn = dict(
        zip(pairs, GNNExplainerContext(torch_model, graph).explain_batch(pairs, epochs=GNN_STEPS, seed=config.SEED))
    )
    print("[quality] GNNExplainer done", flush=True)

    _, items_emb = model.final_embeddings(graph)
    score_cache, layer_cache = ScoreTermsCache(model, graph), GraphLayerCache(model, graph)
    sizes = range(1, MAX_M + 1)
    ranks: dict[str, list[list[int]]] = {name: [] for name in METHODS}
    original, users, rows = [], [], []
    t0 = time.perf_counter()
    for n_done, (user, targets) in enumerate(workload, start=1):
        cache = build_user_perturbation_cache(model, graph, user, layer_cache=layer_cache)
        for item in targets:
            eq3 = eq3_order(score_cache, user, item)
            orders = {
                LOO: explain_recommendation_from_cache(cache, item)[0],
                "CoSRec": cosrec[(user, item)],
                "Score Terms": eq3,
                "GNNExplainer": gnn[(user, item)],
                "Embedding Similarity": explain_embedding_similarity(
                    model, graph, user, item, item_embeddings=items_emb
                ),
                "Random": explain_random(graph, user, item, seed=config.SEED),
            }
            for name, options in SEARCH_VARIANTS.items():
                orders[name] = explain_counterfactual_search(
                    model, graph, user, item, max_steps=MAX_M, top_k=TOP_K, cache=cache, eq3_order=eq3, **options
                )
            users.append(user)
            for name in METHODS:
                joint = evaluate_joint_removal(
                    model, graph, user, item, orders[name], sizes=sizes, top_k=TOP_K, cache=cache
                )
                new_ranks = [int(joint[m]["new_rank"]) for m in sizes]
                ranks[name].append(new_ranks)
                rows.append(
                    [user, item, joint[1]["original_rank"], len(cache.history), name, *new_ranks]
                    + [" ".join(str(int(x)) for x in orders[name][:MAX_M])]
                )
            original.append(int(joint[1]["original_rank"]))
        if n_done % 10 == 0 or n_done == len(workload):
            print(f"[quality] {n_done}/{len(workload)} users in {time.perf_counter() - t0:.0f}s", flush=True)

    with (out / "cases.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["user", "item", "original_rank", "history_size", "method"]
            + [f"rank_m{m}" for m in sizes]
            + ["removed_items_in_order"]
        )
        writer.writerows(rows)
    arrays = {name: np.asarray(r) for name, r in ranks.items()}
    overall, paired, by_rank = summarise(arrays, np.asarray(original), np.asarray(users), args.n_boot)
    history = np.asarray([graph.user_degree(u) for u, _ in workload])
    payload = {
        "setup": {
            "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            "accuracy": accuracy,
            "top_k": TOP_K,
            "n_users": len(workload),
            "n_cases": len(original),
            "seed": config.SEED,
            "original_ranks": sorted(set(original)),
            "history_size": {
                "min": int(history.min()), "median": float(np.median(history)), "max": int(history.max())
            },
            "n_boot": args.n_boot,
            "interval": "95% percentile bootstrap, resampling users",
        },
        "overall": overall,
        "full_minus_other": paired,
        "by_original_rank": by_rank,
    }
    (out / "quality.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"[quality] wrote {out / 'quality.json'}", flush=True)


# -------------------------------------------------------------------- timing
def explain_all(name: str, torch_model, model, graph, workload, triples):
    """Run one method alone. Returns (setup seconds, explanation seconds, sets scored per case)."""
    pairs = [(u, i) for u, i, _ in triples]
    n_sets: list[int] = []
    t0 = time.perf_counter()
    if name in (LOO, FULL):
        layer_cache = GraphLayerCache(model, graph)
        score_cache = ScoreTermsCache(model, graph) if name == FULL else None
        t1 = time.perf_counter()
        for user, targets in workload:
            cache = build_user_perturbation_cache(model, graph, user, layer_cache=layer_cache)
            for item in targets:
                if name == LOO:
                    explain_recommendation_from_cache(cache, item)
                    n_sets.append(0)
                else:
                    fork = cache.fork()  # no reuse of sets scored for another item
                    explain_counterfactual_search(
                        model, graph, user, item, max_steps=MAX_M, top_k=TOP_K, cache=fork,
                        eq3_order=eq3_order(score_cache, user, item),
                    )
                    n_sets.append(fork.n_subset_evals)
    elif name == "CoSRec":
        ctx = CoSRecContext(torch_model, graph)
        t1 = time.perf_counter()
        ctx.explain_batch(triples, epochs=COSREC_STEPS)
    elif name == "GNNExplainer":
        ctx = GNNExplainerContext(torch_model, graph)
        t1 = time.perf_counter()
        ctx.explain_batch(pairs, epochs=GNN_STEPS, seed=config.SEED)
    elif name == "Score Terms":
        score_cache = ScoreTermsCache(model, graph)
        t1 = time.perf_counter()
        for user, item in pairs:
            eq3_order(score_cache, user, item)
    elif name == "Embedding Similarity":
        _, items_emb = model.final_embeddings(graph)
        t1 = time.perf_counter()
        for user, item in pairs:
            explain_embedding_similarity(model, graph, user, item, item_embeddings=items_emb)
    else:
        t1 = time.perf_counter()
        for user, item in pairs:
            explain_random(graph, user, item, seed=config.SEED)
    return t1 - t0, time.perf_counter() - t1, n_sets


def run_timing(args, out: Path) -> None:
    torch_model, model, graph, _ = load(args.checkpoint)
    workload = select_evaluation_users_and_targets(model, graph, args.timing_users, 5, top_k=TOP_K)
    triples = boundary_triples(model, graph, workload)
    for name in TIMED:  # untimed warm-up
        explain_all(name, torch_model, model, graph, workload[:2], triples[:10])
    results: dict[str, dict[str, object]] = {name: {"setup_ms": [], "ms": []} for name in TIMED}
    for rep in range(args.repeats):
        for name in TIMED:
            setup, total, n_sets = explain_all(name, torch_model, model, graph, workload, triples)
            results[name]["setup_ms"].append(1000 * setup)
            results[name]["ms"].append(1000 * total / len(triples))
            if n_sets:
                results[name]["search_sets_mean"] = float(np.mean(n_sets))
                results[name]["search_sets_max"] = int(np.max(n_sets))
            print(f"[timing] run {rep + 1} {name}: {results[name]['ms'][-1]:.2f} ms", flush=True)
    for r in results.values():
        r["median_ms"] = float(np.median(r["ms"]))
        r["median_setup_ms"] = float(np.median(r["setup_ms"]))
    single = float(np.mean([graph.user_degree(u) for u, _ in workload]))
    payload = {
        "device": "cpu",
        "n_cases": len(triples),
        "single_removals_per_user_mean": single,
        "targets_per_user": 5,
        "note": "Single removals are shared by the 5 items of a user and included in ms. "
        "CoSRec and GNNExplainer run in batches of 64.",
        "methods": results,
    }
    (out / "timing.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[timing] wrote {out / 'timing.json'}", flush=True)


# -------------------------------------------------------------------- memory
def run_memory_worker(args) -> None:
    import psutil

    torch_model, model, graph, _ = load(args.checkpoint)
    workload = select_evaluation_users_and_targets(model, graph, args.timing_users, 5, top_k=TOP_K)
    triples = boundary_triples(model, graph, workload)
    process, stop, peak = psutil.Process(), threading.Event(), [0]

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], process.memory_info().rss)
            stop.wait(0.002)

    base = process.memory_info().rss
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    explain_all(args.memory_method, torch_model, model, graph, workload, triples)
    stop.set()
    thread.join()
    print(f"PEAK_MB={(peak[0] - base) / 2**20:.1f}", flush=True)


def run_memory(args, out: Path) -> None:
    peaks = {}
    for name in TIMED:
        cmd = [
            sys.executable, "-m", "experiments.run_step1", "--stage", "memory", "--memory-method", name,
            "--timing-users", str(args.timing_users), "--checkpoint", str(args.checkpoint), "--out", str(out),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=config.ROOT, check=True)
        peaks[name] = float(done.stdout.rsplit("PEAK_MB=", 1)[1])
        print(f"[memory] {name}: {peaks[name]:.1f} MB", flush=True)
    (out / "memory.json").write_text(json.dumps({"peak_extra_mb": peaks}, indent=2), encoding="utf-8")


def main() -> None:
    global TOP_K
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("quality", "timing", "memory"), required=True)
    parser.add_argument("--n-users", type=int, default=100)
    parser.add_argument("--timing-users", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint_path())
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="List length K (quality stage only)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--memory-method", choices=TIMED, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.top_k != config.TOP_K and args.stage != "quality":
        parser.error("--top-k only applies to --stage quality")
    TOP_K = args.top_k
    if args.out is None:  # other list lengths never overwrite the main results
        base = config.RESULTS_DIR / "step1"
        args.out = base if TOP_K == config.TOP_K else base / f"k{TOP_K}"
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"No checkpoint at {args.checkpoint}; this script does not train.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "quality":
        run_quality(args, args.out)
    elif args.stage == "timing":
        run_timing(args, args.out)
    elif args.memory_method:
        run_memory_worker(args)
    else:
        run_memory(args, args.out)


if __name__ == "__main__":
    main()
