"""Run CoSRec with the settings of the authors' code (beta 5, learning rate 0.2, 20 steps).

Checks that our own settings (beta 1, learning rate 0.15) do not weaken the baseline. Uses the
main LightGCN checkpoint (checkpoints/lgn-ml-100k-3-64-ep500.pth.tar on the main branch) and
writes one row per recommendation: the original rank and the rank after removing the first
1-10 items. At K = 1 it also removes 5% and 10% of the history (columns b5 and b10), the
budgets used in the CoSRec paper.

    python -m experiments.check_cosrec_settings --checkpoint <file> --out <csv>
    python -m experiments.check_cosrec_settings --checkpoint <file> --out <csv> --top-k 1 --all-users
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import experiments.run_step1 as step1
from explanations.cosrec import CoSRecContext


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--all-users", action="store_true", help="explain the top item of every user")
    p.add_argument("--beta", type=float, default=5.0)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0, help="only the first cases, for a quick test")
    args = p.parse_args()

    step1.TOP_K = args.top_k
    torch_model, model, graph, _ = step1.load(args.checkpoint)
    if args.all_users:
        users_emb, items_emb = model.final_embeddings(graph)
        workload = [
            (u, [int(model.top_k(items_emb @ users_emb[u], k=1, candidate_mask=graph.candidate_mask(u))[0])])
            for u in range(graph.n_users)
        ]
    else:
        targets = 1 if args.top_k == 1 else 5
        workload = step1.select_evaluation_users_and_targets(model, graph, 100, targets, top_k=args.top_k)
    triples = step1.boundary_triples(model, graph, workload)
    triples = triples[: args.limit] if args.limit else triples
    context = CoSRecContext(torch_model, graph, device="cpu")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["user", "item", "hist", "orig"] + [f"m{m}" for m in range(1, 11)] + ["b5", "b10"])
        for start in range(0, len(triples), 32):
            chunk = triples[start : start + 32]
            orders = context.explain_batch(chunk, epochs=20, beta=args.beta, lr=args.lr, batch_size=32)
            for (user, item, _), order in zip(chunk, orders):
                mask, n = graph.candidate_mask(user), len(order)

                def rank(m: int) -> int:
                    changed = graph.without_edges(user, order[:m]) if m else graph
                    u_emb, i_emb = model.final_embeddings(changed)
                    return int(model.ranks_for_items(i_emb @ u_emb[user], np.array([item]), mask)[0])

                budgets = [rank(max(1, int(n * b))) for b in (0.05, 0.10)] if args.top_k == 1 else [0, 0]
                writer.writerow([user, item, n, rank(0)] + [rank(min(m, n)) for m in range(1, 11)] + budgets)
            print(f"{start + len(chunk)}/{len(triples)}", flush=True)


if __name__ == "__main__":
    main()
