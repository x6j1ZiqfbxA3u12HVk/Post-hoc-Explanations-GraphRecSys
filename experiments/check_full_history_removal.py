"""Remove the whole history of each user and compare with Beam+Swap on the same recommendations.

Uses the main LightGCN checkpoint and the per-case file results/step1/cases.csv that belongs to
it (both on the main branch). Writes one row per recommendation.

    python -m experiments.check_full_history_removal --checkpoint <file> --cases <csv> --out <csv>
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

    scores: dict[int, np.ndarray] = {}
    rows = []
    for r in cases:
        user, item = int(r["user"]), int(r["item"])
        if user not in scores:
            users_emb, items_emb = model.final_embeddings(graph.without_edges(user, graph.user_items(user)))
            scores[user] = items_emb @ users_emb[user]
        rank = int(model.ranks_for_items(scores[user], np.array([item]), graph.candidate_mask(user))[0])
        beam_ranks = [int(r[f"rank_m{m}"]) for m in range(1, 11)]
        rows.append([user, item, int(r["original_rank"]), rank, int(rank > TOP_K), int(max(beam_ranks) > TOP_K)])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "original_rank", "rank_without_history", "full_removal_exits", "beam_swap_exits"])
        writer.writerows(rows)

    full, beam = np.array([r[4:] for r in rows], dtype=bool).T
    print(f"{len(rows)} cases: full removal exits {full.sum()}, Beam+Swap exits {beam.sum()}")
    print(f"Beam+Swap fails: {(~beam).sum()}, of which full removal exits {(full & ~beam).sum()}, stays {(~full & ~beam).sum()}")
    print(f"Beam+Swap exits but full removal does not: {(beam & ~full).sum()}")


if __name__ == "__main__":
    main()
