"""GNNExplainer baseline (Ying et al., NeurIPS 2019).

Follows the PyTorch Geometric edge-mask formulation: the mask scales normalised messages and
node degrees are not recomputed. Small graphs use dense propagation; larger graphs use sparse
edge-list propagation.
"""
from __future__ import annotations

from math import sqrt
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from models.lightgcn import Graph, LightGCN
from models.torch_lightgcn import TorchLightGCN
from utils.runtime import get_default_device


class GNNExplainerContext:
    """Graph tensors reused across GNNExplainer optimisations."""

    def __init__(
        self,
        model: TorchLightGCN | LightGCN,
        graph: Graph,
        device: str | None = None,
    ):
        self.device = torch.device(device if device is not None else get_default_device())
        if isinstance(model, LightGCN):
            self.torch_model = TorchLightGCN.from_numpy_model(model).to(self.device)
        else:
            self.torch_model = TorchLightGCN.from_numpy_model(model.to_numpy_model()).to(self.device)
        self.torch_model.eval()
        for param in self.torch_model.parameters():
            param.requires_grad_(False)

        self.graph = graph
        r_norm_csr = graph.bipartite_norm()
        self.indptr = r_norm_csr.indptr
        self.num_edges = int(r_norm_csr.nnz)
        self.num_nodes = graph.n_users + graph.n_items

        self.rows_t = torch.from_numpy(graph.rows).to(device=self.device, dtype=torch.long)
        self.cols_t = torch.from_numpy(graph.cols).to(device=self.device, dtype=torch.long)
        self.base_norm_w = torch.from_numpy(r_norm_csr.data).to(device=self.device, dtype=torch.float32)

        self.use_dense = (graph.n_users * graph.n_items) <= 4_000_000
        if self.use_dense:
            self.flat_idx = self.rows_t * graph.n_items + self.cols_t
        else:
            self.fixed_deg_u = torch.from_numpy(graph.user_degrees()).to(device=self.device, dtype=torch.float32)
            self.fixed_deg_i = torch.from_numpy(graph.item_degrees()).to(device=self.device, dtype=torch.float32)

    def _masked_score(self, user: int, target_item: int, mask_probs: torch.Tensor) -> torch.Tensor:
        if self.use_dense:
            r_flat = torch.zeros(
                self.graph.n_users * self.graph.n_items,
                dtype=torch.float32,
                device=self.device,
            )
            r_flat.scatter_(0, self.flat_idx, self.base_norm_w * mask_probs)
            r_masked = r_flat.view(self.graph.n_users, self.graph.n_items)
            r_masked_t = r_masked.t()

            u_emb = self.torch_model.embedding_user.weight
            i_emb = self.torch_model.embedding_item.weight
            u_acc = u_emb
            i_acc = i_emb
            for _ in range(self.torch_model.n_layers):
                u_emb, i_emb = r_masked @ i_emb, r_masked_t @ u_emb
                u_acc = u_acc + u_emb
                i_acc = i_acc + i_emb

            alpha = self.torch_model.alpha
            return torch.sum((u_acc[user] * alpha) * (i_acc[target_item] * alpha))

        final_u, final_i = self.torch_model.propagate_weighted_edges(
            self.rows_t,
            self.cols_t,
            mask_probs,
            recompute_degrees=False,
            fixed_deg_u=self.fixed_deg_u,
            fixed_deg_i=self.fixed_deg_i,
        )
        return torch.sum(final_u[user] * final_i[target_item])

    def learn_user_edge_masks(
        self,
        user: int,
        target_item: int,
        epochs: int = 30,
        lr: float = 0.06,
        edge_size: float = 0.005,
        edge_ent: float = 1.0,
        seed: int = 2020,
    ) -> tuple[np.ndarray, np.ndarray]:
        user = int(user)
        history = self.graph.user_items(user)
        if len(history) == 0:
            return history, np.empty(0, dtype=np.float64)

        start, end = int(self.indptr[user]), int(self.indptr[user + 1])
        eps = 1e-15
        gen = torch.Generator()
        gen.manual_seed(int(seed) + user * 10_007 + int(target_item))

        std = torch.nn.init.calculate_gain("relu") * sqrt(2.0 / (2.0 * self.num_nodes))
        init_noise = torch.randn(self.num_edges, generator=gen).to(self.device) * std
        raw_mask = torch.nn.Parameter(init_noise)
        optimizer = torch.optim.Adam([raw_mask], lr=lr)
        hard_edge_mask: torch.Tensor | None = None

        # Centre the score on the full-graph score so softplus does not saturate.
        with torch.no_grad():
            base_score = self._masked_score(
                user, int(target_item), torch.ones(self.num_edges, device=self.device)
            )

        for step in range(epochs):
            optimizer.zero_grad()
            m_all = torch.sigmoid(raw_mask)
            score = self._masked_score(user, int(target_item), m_all)
            loss = F.softplus(-(score - 0.5 * base_score))

            if hard_edge_mask is not None:
                m_active = m_all[hard_edge_mask]
                size_loss = edge_size * torch.sum(m_active)
                ent = -m_active * torch.log(m_active + eps) - (1.0 - m_active) * torch.log(1.0 - m_active + eps)
                loss = loss + size_loss + edge_ent * torch.mean(ent)

            loss.backward()
            if step == 0 and raw_mask.grad is not None:
                hard_edge_mask = raw_mask.grad != 0.0
            optimizer.step()

        learned = torch.sigmoid(raw_mask.detach()).cpu().numpy()[start:end].astype(np.float64)
        return history, learned

    def explain_batch(
        self,
        pairs: Sequence[tuple[int, int]],
        epochs: int = 30,
        lr: float = 0.06,
        edge_size: float = 0.005,
        edge_ent: float = 1.0,
        seed: int = 2020,
        batch_size: int = 64,
    ) -> list[np.ndarray]:
        """Optimise up to `batch_size` edge masks jointly with batched dense propagation.

        Sparse graphs fall back to one optimisation per pair.
        """
        if not pairs:
            return []
        if not self.use_dense:
            return [
                explain_gnn_explainer(
                    self.torch_model,
                    self.graph,
                    u,
                    t,
                    epochs=epochs,
                    lr=lr,
                    edge_size=edge_size,
                    edge_ent=edge_ent,
                    seed=seed,
                    context=self,
                )
                for u, t in pairs
            ]

        eps = 1e-15
        dev = self.device
        std = torch.nn.init.calculate_gain("relu") * sqrt(2.0 / (2.0 * self.num_nodes))
        u0_base = self.torch_model.embedding_user.weight
        i0_base = self.torch_model.embedding_item.weight
        alpha = self.torch_model.alpha
        n_u, n_i = self.graph.n_users, self.graph.n_items
        results: list[np.ndarray] = []

        for c_start in range(0, len(pairs), batch_size):
            chunk = pairs[c_start : c_start + batch_size]
            b_len = len(chunk)

            # Same per-pair initialisation as `learn_user_edge_masks`.
            init_rows = []
            for u_val, t_val in chunk:
                gen = torch.Generator()
                gen.manual_seed(int(seed) + int(u_val) * 10_007 + int(t_val))
                init_rows.append(torch.randn(self.num_edges, generator=gen) * std)
            raw_mask = torch.nn.Parameter(torch.stack(init_rows, dim=0).to(dev))
            optimizer = torch.optim.Adam([raw_mask], lr=lr)

            users_b = torch.tensor([int(u) for u, _ in chunk], device=dev, dtype=torch.long)
            items_b = torch.tensor([int(t) for _, t in chunk], device=dev, dtype=torch.long)
            b_arange = torch.arange(b_len, device=dev, dtype=torch.long)
            idx_2d = self.flat_idx.unsqueeze(0).expand(b_len, -1)
            norm_w_2d = self.base_norm_w.unsqueeze(0)

            def _batch_scores(m_probs: torch.Tensor) -> torch.Tensor:
                r_flat = torch.zeros((b_len, n_u * n_i), dtype=torch.float32, device=dev)
                r_flat.scatter_(1, idx_2d, norm_w_2d * m_probs)
                r_m = r_flat.view(b_len, n_u, n_i)
                r_mt = r_m.transpose(1, 2)
                u_cur = u0_base.unsqueeze(0).expand(b_len, -1, -1)
                i_cur = i0_base.unsqueeze(0).expand(b_len, -1, -1)
                u_acc = u_cur.clone()
                i_acc = i_cur.clone()
                for _ in range(self.torch_model.n_layers):
                    u_cur, i_cur = torch.bmm(r_m, i_cur), torch.bmm(r_mt, u_cur)
                    u_acc = u_acc + u_cur
                    i_acc = i_acc + i_cur
                u_sel = u_acc[b_arange, users_b] * alpha
                i_sel = i_acc[b_arange, items_b] * alpha
                return torch.sum(u_sel * i_sel, dim=1)

            with torch.no_grad():
                base_scores = _batch_scores(torch.ones((b_len, self.num_edges), device=dev))

            hard_f: torch.Tensor | None = None
            hard_counts: torch.Tensor | None = None

            for step in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                m_all = torch.sigmoid(raw_mask)
                scores = _batch_scores(m_all)
                loss_vec = F.softplus(-(scores - 0.5 * base_scores))

                if hard_f is not None and hard_counts is not None:
                    size_vec = edge_size * torch.sum(m_all * hard_f, dim=1)
                    ent_mat = -m_all * torch.log(m_all + eps) - (1.0 - m_all) * torch.log(1.0 - m_all + eps)
                    ent_vec = edge_ent * (torch.sum(ent_mat * hard_f, dim=1) / hard_counts)
                    loss_vec = loss_vec + size_vec + ent_vec

                loss = torch.sum(loss_vec)
                loss.backward()
                if step == 0 and raw_mask.grad is not None:
                    hard_f = (raw_mask.grad != 0.0).to(torch.float32)
                    hard_counts = torch.sum(hard_f, dim=1).clamp(min=1.0)
                optimizer.step()

            probs_np = torch.sigmoid(raw_mask.detach()).cpu().numpy()
            for row_i, (u_val, _) in enumerate(chunk):
                u_int = int(u_val)
                history = self.graph.user_items(u_int)
                if len(history) == 0:
                    results.append(history)
                    continue
                s_idx, e_idx = int(self.indptr[u_int]), int(self.indptr[u_int + 1])
                m_vals = probs_np[row_i, s_idx:e_idx].astype(np.float64)
                order = np.lexsort((history, -m_vals))
                results.append(history[order].astype(np.int64, copy=False))

        return results


def explain_gnn_explainer(
    model: TorchLightGCN | LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    epochs: int = 30,
    lr: float = 0.06,
    edge_size: float = 0.005,
    edge_ent: float = 1.0,
    seed: int = 2020,
    context: GNNExplainerContext | None = None,
) -> np.ndarray:
    """Order N_u by descending learned edge mask M_{(u, j)}."""
    ctx = context if context is not None else GNNExplainerContext(model, graph)
    history, mask_vals = ctx.learn_user_edge_masks(
        user=user,
        target_item=target_item,
        epochs=epochs,
        lr=lr,
        edge_size=edge_size,
        edge_ent=edge_ent,
        seed=seed,
    )
    if len(history) == 0:
        return history

    order = np.lexsort((history, -mask_vals))
    return history[order].astype(np.int64, copy=False)
