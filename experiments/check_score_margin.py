"""Compare the score of the recommended item with the item at rank K+1 before and after Beam+Swap's
ten removals, for the recommendations where Beam+Swap fails and where it succeeds.

Uses the main LightGCN checkpoint and results/step1/cases.csv (both on the main branch).

    python -m experiments.check_score_margin --checkpoint <file> --cases <csv> --out <csv>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.run_step1 import TOP_K, load


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    _, model, graph, _ = load(args.checkpoint)
    with args.cases.open(encoding="utf-8") as fh:
        cases = [r for r in csv.DictReader(fh) if r["method"] == "Beam+Swap (full)"]
    users_emb, items_emb = model.final_embeddings(graph)

    rows = []
    for r in cases:
        user, item = int(r["user"]), int(r["item"])
        removed = np.array([int(x) for x in r["removed_items_in_order"].split()[:10]])
        before = items_emb @ users_emb[user]
        u_emb, i_emb = model.final_embeddings(graph.without_edges(user, removed))
        after = i_emb @ u_emb[user]
        # item at rank K+1 on the full graph
        other = int(model.top_k(before, k=TOP_K + 1, candidate_mask=graph.candidate_mask(user))[TOP_K])
        success = int(max(int(r[f"rank_m{m}"]) for m in range(1, 11)) > TOP_K)
        rows.append([user, item, int(r["original_rank"]), success, before[item], after[item], before[other], after[other]])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "original_rank", "beam_swap_exits", "score_before", "score_after",
                         "rank21_score_before", "rank21_score_after"])
        writer.writerows([r[:4] + [f"{x:.6f}" for x in r[4:]] for r in rows])

    a = np.array(rows, dtype=float)
    for name, flag in (("fails", 0), ("succeeds", 1)):
        x = a[a[:, 3] == flag]
        print(f"Beam+Swap {name} ({len(x)}): item {np.mean(x[:, 5] - x[:, 4]):.2f}, rank 21 {np.mean(x[:, 7] - x[:, 6]):.2f}, "
              f"lead {np.mean(x[:, 4] - x[:, 6]):.2f} -> {np.mean(x[:, 5] - x[:, 7]):.2f}")


if __name__ == "__main__":
    main()
