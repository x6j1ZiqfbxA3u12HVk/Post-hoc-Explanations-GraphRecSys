"""LightGCN and SimGCL training.

- Normal(0, 0.1) initialisation of the layer-0 embeddings E^(0).
- One epoch samples |E| (user, positive, negative) triples as in LightGCN's
  `UniformSample_original`; negatives that hit a training edge are redrawn.
- BPR loss with batch L2 regularisation of E^(0); SimGCL adds its InfoNCE term.

Usage: python -m training.train --dataset ml-100k --model lightgcn
"""
from __future__ import annotations

import os

# Thread counts must be set before numpy, scipy or torch are imported.
_DEFAULT_THREADS = str(os.cpu_count() or 8)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, _DEFAULT_THREADS)

import argparse
import json
from pathlib import Path
import time
from typing import Mapping

import numpy as np
import torch

import config
from data.gowalla import load_gowalla_split
from data.movielens1m import load_movielens_1m_split
from data.movielens100k import N_ITEMS, N_USERS, load_movielens_split
from evaluation.metrics import build_user_item_dict, evaluate_recommendations
from models.lightgcn import Graph, LightGCN
from models.simgcl import TorchSimGCL
from models.torch_lightgcn import (
    TorchLightGCN,
    build_torch_bipartite_csr,
    build_torch_bipartite_norm,
    build_torch_norm_adj,
)
from utils.runtime import LiveStatusTracker, configure_compute_runtime, get_default_device


class _GPUBPRSampler:
    """BPR triple sampler that keeps the graph on the device."""

    def __init__(self, graph: Graph, device: torch.device, seed: int):
        self.device = device
        self.n_items = int(graph.n_items)
        self.n_samples = int(graph.num_edges)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(seed))

        indptr_np = graph.R.indptr.astype(np.int64, copy=False)
        indices_np = graph.R.indices.astype(np.int64, copy=False)
        degs_np = np.diff(indptr_np)
        active_np = np.flatnonzero((degs_np > 0) & (degs_np < graph.n_items)).astype(np.int64)

        self.active_users = torch.from_numpy(active_np).to(device=device, dtype=torch.long)
        self.indptr = torch.from_numpy(indptr_np).to(device=device, dtype=torch.long)
        self.indices = torch.from_numpy(indices_np).to(device=device, dtype=torch.long)
        self.pos_mask = torch.from_numpy(graph.R.toarray() > 0).to(device=device, dtype=torch.bool)

    def sample_epoch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_pick = torch.randint(
            0, self.active_users.numel(), (self.n_samples,), generator=self.gen, device=self.device
        )
        users = self.active_users[u_pick]

        starts = self.indptr[users]
        degs = (self.indptr[users + 1] - starts).to(torch.float32)
        offsets = (
            torch.rand((self.n_samples,), generator=self.gen, device=self.device) * degs
        ).to(torch.long)
        pos_items = self.indices[starts + offsets]

        neg_items = torch.randint(
            0, self.n_items, (self.n_samples,), generator=self.gen, device=self.device
        )
        bad = self.pos_mask[users, neg_items]
        while bool(bad.any()):
            n_bad = int(bad.sum().item())
            neg_items[bad] = torch.randint(
                0, self.n_items, (n_bad,), generator=self.gen, device=self.device
            )
            bad = self.pos_mask[users, neg_items]

        return users, pos_items, neg_items


def _prepare_csr_sampler(graph: Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CSR offsets and sorted edge keys u * |I| + i used by `uniform_bpr_sample`."""
    indptr = graph.R.indptr.astype(np.int64, copy=False)
    indices = graph.R.indices.astype(np.int64, copy=False)
    degs = np.diff(indptr)
    active_users = np.flatnonzero((degs > 0) & (degs < graph.n_items)).astype(np.int64)
    # Canonical CSR is sorted by row then column, so the keys are strictly increasing.
    edge_keys = graph.rows * np.int64(graph.n_items) + graph.cols
    return active_users, indptr, indices, edge_keys


def uniform_bpr_sample(
    active_users: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_keys: np.ndarray,
    n_items: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised equivalent of LightGCN's `UniformSample_original`."""
    sampled_users = rng.choice(active_users, size=n_samples, replace=True)

    u_starts = indptr[sampled_users]
    u_degs = indptr[sampled_users + 1] - u_starts
    pos_offsets = (rng.random(n_samples) * u_degs).astype(np.int64)
    pos_items = indices[u_starts + pos_offsets]

    neg_items = rng.integers(0, n_items, size=n_samples, dtype=np.int64)
    n_edges = len(edge_keys)
    n_items_64 = np.int64(n_items)

    if n_edges > 0:
        while True:
            cand_keys = sampled_users * n_items_64 + neg_items
            pos = np.searchsorted(edge_keys, cand_keys)
            colliding = (pos < n_edges) & (edge_keys[np.minimum(pos, n_edges - 1)] == cand_keys)
            if not np.any(colliding):
                break
            neg_items[colliding] = rng.integers(0, n_items, size=int(np.sum(colliding)), dtype=np.int64)

    return sampled_users, pos_items, neg_items


def train_lightgcn(
    train_graph: Graph,
    test_items_by_user: Mapping[int, set[int]] | None = None,
    model_type: str = "lightgcn",
    n_layers: int = config.N_LAYERS,
    emb_dim: int = config.EMB_DIM,
    lr: float = config.LEARNING_RATE,
    l2_weight: float = config.L2_WEIGHT,
    batch_size: int = config.BATCH_SIZE,
    epochs: int = config.EPOCHS,
    seed: int = config.SEED,
    top_k: int = config.TOP_K,
    eval_every: int = config.EVAL_EVERY,
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
    verbose: bool = True,
    tracker: LiveStatusTracker | None = None,
    high_priority: bool = True,
    num_threads: int | None = None,
    patience: int | None = None,
) -> tuple[TorchLightGCN, LightGCN, list[dict[str, float]]]:
    """Train LightGCN or SimGCL and return `(torch_model, numpy_model, history)`.

    With `patience`, training stops once Recall@K on `test_items_by_user` (then a validation set)
    has not improved for `patience` evaluations in a row."""
    configure_compute_runtime(high_priority=high_priority, num_threads=num_threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch_device = torch.device(device if device is not None else get_default_device())

    model_kind = model_type.lower().strip()
    if model_kind == "simgcl":
        model: TorchLightGCN = TorchSimGCL(
            n_users=train_graph.n_users,
            n_items=train_graph.n_items,
            emb_dim=emb_dim,
            n_layers=n_layers,
            init_std=config.INIT_STD,
            eps=config.SIMGCL_EPS,
            cl_rate=config.SIMGCL_CL_RATE,
            temperature=config.SIMGCL_TEMP,
            seed=seed,
        ).to(torch_device)
    elif model_kind == "lightgcn":
        model = TorchLightGCN(
            n_users=train_graph.n_users,
            n_items=train_graph.n_items,
            emb_dim=emb_dim,
            n_layers=n_layers,
            init_std=config.INIT_STD,
            seed=seed,
        ).to(torch_device)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'lightgcn' or 'simgcl'.")

    if torch_device.type == "cuda":
        # Dense R~ for graphs up to 25M user-item entries (MovieLens 100K and 1M), sparse otherwise.
        if (train_graph.n_users * train_graph.n_items) <= 25_000_000:
            norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = build_torch_bipartite_norm(
                train_graph, device=torch_device, dtype=torch.float32
            )
        else:
            norm_adj = build_torch_norm_adj(train_graph, device=torch_device, dtype=torch.float32)
    else:
        norm_adj = build_torch_bipartite_csr(train_graph, device=torch_device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    use_gpu_sampler = (
        torch_device.type == "cuda" and (train_graph.n_users * train_graph.n_items) <= 25_000_000
    )
    gpu_sampler = _GPUBPRSampler(train_graph, torch_device, seed=seed) if use_gpu_sampler else None
    active_users, indptr, indices, edge_keys = (
        (np.empty(0), np.empty(0), np.empty(0), np.empty(0))
        if use_gpu_sampler
        else _prepare_csr_sampler(train_graph)
    )
    n_samples = train_graph.num_edges
    history: list[dict[str, float]] = []
    latest_eval: dict[str, float] = {}
    best_recall, evals_since_best = -1.0, 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        if gpu_sampler is not None:
            users_t, pos_t, neg_t = gpu_sampler.sample_epoch()
        else:
            users_np, pos_np, neg_np = uniform_bpr_sample(
                active_users,
                indptr,
                indices,
                edge_keys,
                n_items=train_graph.n_items,
                n_samples=n_samples,
                rng=rng,
            )
            users_t = torch.from_numpy(users_np).to(torch_device, non_blocking=True)
            pos_t = torch.from_numpy(pos_np).to(torch_device, non_blocking=True)
            neg_t = torch.from_numpy(neg_np).to(torch_device, non_blocking=True)

        # Accumulate on the device to avoid a host sync per batch.
        total_loss_t = torch.zeros((), dtype=torch.float32, device=torch_device)
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, TorchSimGCL):
                loss, _, _ = model.simgcl_loss(
                    norm_adj,
                    users_t[start:end],
                    pos_t[start:end],
                    neg_t[start:end],
                    l2_weight=l2_weight,
                )
            else:
                loss, _, _ = model.bpr_loss(
                    norm_adj,
                    users_t[start:end],
                    pos_t[start:end],
                    neg_t[start:end],
                    l2_weight=l2_weight,
                )
            loss.backward()
            optimizer.step()
            total_loss_t = total_loss_t + loss.detach()
            n_batches += 1

        avg_loss = float(total_loss_t.item()) / max(n_batches, 1)
        elapsed = float(time.perf_counter() - t0)
        should_eval = eval_every > 0 and (epoch == 1 or epoch % eval_every == 0 or epoch == epochs)

        if should_eval:
            record: dict[str, float] = {
                "epoch": int(epoch),
                "loss": avg_loss,
                "elapsed_sec": elapsed,
            }
            if test_items_by_user is not None:
                np_model = model.to_numpy_model()
                metrics = evaluate_recommendations(np_model, train_graph, test_items_by_user, k=top_k)
                record.update(metrics)
                if metrics[f"recall@{top_k}"] > best_recall:
                    best_recall, evals_since_best = metrics[f"recall@{top_k}"], 0
                else:
                    evals_since_best += 1
                latest_eval = {
                    f"Recall@{top_k}": metrics[f"recall@{top_k}"],
                    f"NDCG@{top_k}": metrics[f"ndcg@{top_k}"],
                }
                if verbose:
                    print(
                        f"[{model_kind.upper()} L={n_layers} | Epoch {epoch:4d}/{epochs}] "
                        f"loss={avg_loss:.4f} | "
                        f"Recall@{top_k}={metrics[f'recall@{top_k}']:.4f} | "
                        f"NDCG@{top_k}={metrics[f'ndcg@{top_k}']:.4f} | "
                        f"{elapsed:.1f}s",
                        flush=True,
                    )
            elif verbose:
                print(
                    f"[{model_kind.upper()} L={n_layers} | Epoch {epoch:4d}/{epochs}] "
                    f"loss={avg_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
            history.append(record)

        if tracker is not None:
            dash_metrics: dict[str, object] = {
                "loss": avg_loss,
                "ep/s": round(epoch / max(elapsed, 1e-6), 2),
                **latest_eval,
            }
            tracker.update(current=epoch, total=epochs, metrics=dash_metrics, force=should_eval)
        if patience is not None and evals_since_best >= patience:
            if verbose:
                print(f"[early stop] no improvement for {patience} evaluations at epoch {epoch}", flush=True)
            break

    model.eval()
    if checkpoint_path is not None:
        saved = model.save_checkpoint(checkpoint_path)
        if verbose:
            print(f"[checkpoint] saved trained weights to {saved}", flush=True)

    return model, model.to_numpy_model(), history


def default_checkpoint_path(
    n_layers: int = config.N_LAYERS,
    emb_dim: int = config.EMB_DIM,
    dataset: str = "ml-100k",
    model_type: str = "lightgcn",
    fold: int = 1,
    epochs: int = config.EPOCHS,
) -> Path:
    prefix = "lgn" if model_type.lower() == "lightgcn" else model_type.lower()
    fold_suffix = f"-fold{fold}" if (dataset == "ml-100k" and fold != 1) else ""
    ep_suffix = "" if int(epochs) == int(config.EPOCHS) else f"-ep{int(epochs)}"
    return config.CHECKPOINTS_DIR / f"{prefix}-{dataset}-{n_layers}-{emb_dim}{fold_suffix}{ep_suffix}.pth.tar"


def load_dataset_graph(dataset: str = "ml-100k", fold: int = 1) -> tuple[Graph, dict[int, set[int]]]:
    name = dataset.lower().strip()
    if name == "ml-100k":
        train_df, test_df = load_movielens_split(config.RAW_DATA_DIR, fold=fold)
        return Graph.from_dataframe(train_df, N_USERS, N_ITEMS), build_user_item_dict(test_df)
    if name == "gowalla":
        train_df, test_df, stats = load_gowalla_split(config.RAW_DATA_DIR)
        return (
            Graph.from_dataframe(train_df, int(stats["n_users"]), int(stats["n_items"])),
            build_user_item_dict(test_df),
        )
    if name == "ml-1m":
        train_df, test_df, _, stats = load_movielens_1m_split(config.RAW_DATA_DIR, seed=config.SEED)
        return (
            Graph.from_dataframe(train_df, int(stats["n_users"]), int(stats["n_items"])),
            build_user_item_dict(test_df),
        )
    raise ValueError(f"Unknown dataset '{dataset}'. Expected 'ml-100k', 'gowalla', or 'ml-1m'.")


def select_epochs(
    model_type: str = "lightgcn",
    n_layers: int = config.N_LAYERS,
    val_fraction: float = 0.1,
    max_epochs: int = config.EPOCHS,
    eval_every: int = 25,
    patience: int = 4,
    seed: int = config.SEED,
) -> dict[str, object]:
    """Choose the number of epochs for MovieLens 100K without the test set.

    Moves `val_fraction` of every user's training ratings (u1.base) to a validation set, trains on
    the rest, and returns the epoch with the best validation Recall@K (early stopping with
    `patience`). The final model is then trained on all training ratings for that many epochs.
    """
    train_df, _ = load_movielens_split(config.RAW_DATA_DIR, fold=1)
    rng = np.random.default_rng(seed)
    val_rows: list[int] = []
    for idx in train_df.groupby("user_id").indices.values():
        if len(idx) >= 2:
            val_rows.extend(rng.choice(idx, size=max(1, round(val_fraction * len(idx))), replace=False).tolist())
    is_val = np.zeros(len(train_df), dtype=bool)
    is_val[val_rows] = True
    fit_graph = Graph.from_dataframe(train_df[~is_val], N_USERS, N_ITEMS)
    val_items = build_user_item_dict(train_df[is_val])
    _, _, history = train_lightgcn(
        fit_graph, val_items, model_type=model_type, n_layers=n_layers, epochs=max_epochs,
        eval_every=eval_every, seed=seed, patience=patience,
    )
    best = max((h for h in history if f"recall@{config.TOP_K}" in h), key=lambda h: h[f"recall@{config.TOP_K}"])
    return {
        "model": model_type, "layers": n_layers, "best_epoch": int(best["epoch"]),
        "best_val_recall": float(best[f"recall@{config.TOP_K}"]), "stopped_at": int(history[-1]["epoch"]),
        "val_fraction": val_fraction, "validation_ratings": int(is_val.sum()), "eval_every": eval_every,
        "patience": patience, "max_epochs": max_epochs, "seed": seed, "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGCN or SimGCL recommender.")
    parser.add_argument("--dataset", choices=["ml-100k", "gowalla", "ml-1m"], default="ml-100k")
    parser.add_argument("--model", choices=["lightgcn", "simgcl"], default="lightgcn")
    parser.add_argument("--layers", type=int, default=config.N_LAYERS)
    parser.add_argument("--dim", type=int, default=config.EMB_DIM)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--decay", type=float, default=config.L2_WEIGHT)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--fold", type=int, default=config.DEFAULT_FOLD)
    parser.add_argument("--eval-every", type=int, default=config.EVAL_EVERY)
    parser.add_argument("--select-epochs", action="store_true",
                        help="MovieLens 100K: choose the epochs on a validation split and write results/epochs/")
    args = parser.parse_args()

    if args.select_epochs:
        result = select_epochs(model_type=args.model, n_layers=args.layers, max_epochs=args.epochs, seed=args.seed)
        out = config.ROOT / "results" / "epochs"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.model}-L{args.layers}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[select-epochs] {args.model} L={args.layers}: best epoch {result['best_epoch']}", flush=True)
        return

    rt_info = configure_compute_runtime(high_priority=True)
    tracker = LiveStatusTracker(
        title=f"Training {args.model.upper()} on {args.dataset}",
        runtime_info=rt_info,
    )
    train_graph, test_items = load_dataset_graph(args.dataset, fold=args.fold)
    ckpt = default_checkpoint_path(
        n_layers=args.layers,
        emb_dim=args.dim,
        dataset=args.dataset,
        model_type=args.model,
        fold=args.fold,
        epochs=args.epochs,
    )

    stage_label = f"Training {args.model.upper()} (L={args.layers}, d={args.dim}, ep={args.epochs}) on {args.dataset}"
    tracker.start_stage(stage_label, total=args.epochs, unit="epochs")
    train_lightgcn(
        train_graph=train_graph,
        test_items_by_user=test_items,
        model_type=args.model,
        n_layers=args.layers,
        emb_dim=args.dim,
        lr=args.lr,
        l2_weight=args.decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        eval_every=args.eval_every,
        checkpoint_path=ckpt,
        verbose=True,
        tracker=tracker,
    )
    tracker.complete_stage(stage_label)
    tracker.finish_all(f"Completed training {ckpt.name}")


if __name__ == "__main__":
    main()
