"""Write per-case results for the runs whose summaries are in results/experiment_results.json.

Loads the saved checkpoints (no training), selects the same users and items as
run_experiment.py and reruns only the explanation step. Writes one CSV row per
(recommendation, method, m) to results/cases/<run>.csv and the score-vs-rank counts by
original rank of the main model to results/cases/score_vs_rank_by_rank.json.

    python -m experiments.export_cases
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import config
from experiments.run_experiment import (
    evaluate_all_methods,
    load_or_train_recommender,
    select_evaluation_users_and_targets,
)
from training.train import load_dataset_graph

OUT = Path(config.RESULTS_DIR) / "cases"
FIELDS = ["user", "item", "original_rank", "method", "m", "new_rank", "exited"]


def run(name, dataset, model_type, n_layers, epochs, n_users, targets, cosrec_epochs, gnn, graphs):
    graph, test = graphs[dataset]
    torch_m, np_m, _ = load_or_train_recommender(
        graph, test, dataset=dataset, model_type=model_type, n_layers=n_layers, epochs=epochs
    )
    workload = select_evaluation_users_and_targets(
        np_m, graph, n_users=n_users, targets_per_user=targets, top_k=config.TOP_K
    )
    rows: list[dict[str, object]] = []
    _, _, diag, _ = evaluate_all_methods(
        torch_m, np_m, graph, workload=workload, sizes=config.ALL_EXPLANATION_SIZES,
        top_k=config.TOP_K, max_m=config.MAX_EXPLANATION_SIZE, cosrec_epochs=cosrec_epochs,
        include_gnn_explainer=gnn, stage_label=name, case_rows=rows,
    )
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[export] {name}: {len(rows)} rows", flush=True)
    return diag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-epochs", type=int, default=500)
    parser.add_argument("--simgcl-epochs", type=int, default=75)
    parser.add_argument("--layer-epochs", type=int, nargs=4, default=[175, 300, 500, 650])
    parser.add_argument("--gowalla-epochs", type=int, default=40)
    parser.add_argument("--ml1m-epochs", type=int, default=120)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    graphs = {d: load_dataset_graph(d) for d in ("ml-100k", "gowalla", "ml-1m")}

    diag = run("main-ml100k-lightgcn", "ml-100k", "lightgcn", 3, args.main_epochs, 100, 5, 20, True, graphs)
    (OUT / "score_vs_rank_by_rank.json").write_text(
        json.dumps(diag["score_drop_by_original_rank"], indent=2), encoding="utf-8"
    )
    run("simgcl-ml100k", "ml-100k", "simgcl", 3, args.simgcl_epochs, 30, 5, 20, False, graphs)
    for layers, epochs in zip(config.LAYER_SWEEP, args.layer_epochs):
        run(f"layers-L{layers}-ml100k", "ml-100k", "lightgcn", layers, epochs, 30, 5, 20, False, graphs)
    run("gowalla-lightgcn", "gowalla", "lightgcn", 3, args.gowalla_epochs, 25, 4, 10, False, graphs)
    run("ml1m-lightgcn", "ml-1m", "lightgcn", 3, args.ml1m_epochs, 25, 4, 10, False, graphs)


if __name__ == "__main__":
    main()
