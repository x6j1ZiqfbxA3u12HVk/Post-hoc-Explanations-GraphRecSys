"""Test every possible set for the recommendations of the main comparison and compare with Beam+Swap.

Shows how often Beam+Swap misses a set, and how often its set is larger than necessary. All sets of
up to ten interactions are tested for users with at most 20 interactions. For longer histories the
number of sets grows too fast, so sets of up to three are tested for users with at most 60
interactions and all pairs for the others.

Uses the main LightGCN checkpoint and results/step1/cases.csv. Scores are computed in float64. Writes
one row per recommendation. Takes about a minute on a GPU.

    python -m experiments.check_exhaustive_search --checkpoint <file> --cases <csv> --out <csv>
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.run_step1 import FULL, MAX_M, TOP_K, load
from models.gpu_delta_engine import GPUDeltaEngine

BATCH = 4096


def largest_size(history_size: int) -> int:
    """Largest set size that is tested exhaustively for a history of this length."""
    if history_size <= 20:
        return min(MAX_M, history_size)
    return 3 if history_size <= 60 else 2


def exits(engine: GPUDeltaEngine, user: int, history: torch.Tensor, size: int, items: torch.Tensor, candidates: torch.Tensor):
    """For every item: does removing any set of `size` interactions push it out of the top K?"""
    n = len(history)
    combos = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n), size)), dtype=np.int64, count=math.comb(n, size) * size
    ).reshape(-1, size)
    found = torch.zeros(len(items), dtype=torch.bool, device=engine.device)
    for start in range(0, len(combos), BATCH):
        sets = history[torch.from_numpy(combos[start : start + BATCH]).to(engine.device)]
        scores = engine._scores(torch.full((len(sets),), user, device=engine.device), sets)
        ranks = 1 + (scores[:, candidates, None] > scores[:, None, items]).sum(1)
        found |= (ranks > TOP_K).any(0)
    return found.cpu().numpy(), len(combos)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=Path("results/step1/cases.csv"))
    p.add_argument("--out", type=Path, default=Path("results/exhaustive_check/cases.csv"))
    args = p.parse_args()

    _, model, graph, _ = load(args.checkpoint)
    engine = GPUDeltaEngine(model, graph)
    by_user = defaultdict(list)
    with args.cases.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == FULL:
                size = next((m for m in range(1, MAX_M + 1) if int(r[f"rank_m{m}"]) > TOP_K), None)
                by_user[int(r["user"])].append((int(r["item"]), int(r["original_rank"]), size))

    rows, n_sets = [], defaultdict(int)
    with torch.no_grad():
        for user, cases in sorted(by_user.items()):
            history = torch.from_numpy(graph.user_items(user)).to(engine.device)
            candidates = torch.from_numpy(np.flatnonzero(graph.candidate_mask(user))).to(engine.device)
            items = torch.tensor([item for item, _, _ in cases], device=engine.device)
            limit, smallest = largest_size(len(history)), [None] * len(cases)
            for size in range(1, limit + 1):
                found, tested = exits(engine, user, history, size, items, candidates)
                n_sets[limit if len(history) > 20 else MAX_M] += tested
                smallest = [size if s is None and f else s for s, f in zip(smallest, found)]
                if None not in smallest:
                    break
            for (item, rank, beam), s in zip(cases, smallest):
                rows.append([user, item, rank, len(history), limit, "" if beam is None else beam, "" if s is None else s])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "original_rank", "history_size", "largest_size_tested", "beam_swap_size", "smallest_size"])
        writer.writerows(rows)

    for name, low, high in (("up to 20", 0, 20), ("21-60", 21, 60), ("above 60", 61, 10**9)):
        part = [(r[4], r[5], r[6]) for r in rows if low <= r[3] <= high]
        limit = MAX_M if high == 20 else part[0][0]
        print(
            f"history {name}: {len(part)} recommendations, sets of up to {limit} tested ({n_sets[limit]:,} sets). "
            f"Beam+Swap finds a set in {sum(b != '' for _, b, _ in part)}, "
            f"misses one in {sum(b == '' and s != '' for _, b, s in part)}, "
            f"and its set is larger than the smallest in {sum(b != '' and s != '' and b > s for _, b, s in part)}"
        )


if __name__ == "__main__":
    main()
