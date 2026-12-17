"""CoSRec baseline (Zhang et al., ICONIP 2026), adapted to return an ordering over N_u.

Layer-0 embeddings stay fixed. A retention vector P in [0.01, 1]^|N_u|, initialised at 0.89,
reweights user u's edges; propagation recomputes degrees from the weighted graph. The loss is

    L = lambda_graph * mean((P - 1)^2) + beta * L_cf + l1_coeff * ||P||_1

with L_cf = y_hat_{u,i} - y_hat_{u,i_{K+1}} (`objective="boundary_margin"`) or y_hat_{u,i}
(`objective="score"`). Edges are removed in ascending order of learned retention.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from models.lightgcn import Graph, LightGCN
from models.torch_lightgcn import TorchLightGCN
from utils.runtime import get_default_device


class CoSRecContext:
    """Graph tensors reused across CoSRec retention optimisations."""

    def __init__(
        self,
        model: TorchLightGCN | LightGCN,
        graph: Graph,
        device: str | None = None,
    ):
        self.device = torch.device(device if device is not None else get_default_device())
        if isinstance(model, LightGCN):
            self.torch_model = TorchLightGCN.from_numpy_model(model).to(self.device)
            self.numpy_model = model
        else:
            self.numpy_model = model.to_numpy_model()
            self.torch_model = TorchLightGCN.from_numpy_model(self.numpy_model).to(self.device)
        self.torch_model.eval()
        for param in self.torch_model.parameters():
            param.requires_grad_(False)

        self.graph = graph
        self.use_dense = (graph.n_users * graph.n_items) <= 4_000_000

        if self.use_dense:
            self.r_binary = torch.from_numpy(graph.R.toarray()).to(device=self.device, dtype=torch.float32)
            self.base_deg_u = torch.from_numpy(graph.user_degrees()).to(device=self.device, dtype=torch.float32)
            self.base_deg_i = torch.from_numpy(graph.item_degrees()).to(device=self.device, dtype=torch.float32)
        else:
            self.indptr = graph.R.indptr
            self.rows_t = torch.from_numpy(graph.rows).to(device=self.device, dtype=torch.long)
            self.cols_t = torch.from_numpy(graph.cols).to(device=self.device, dtype=torch.long)
            self.num_edges = int(graph.num_edges)

    def _forward_user_scores(
        self,
        user: int,
        hist_t: torch.Tensor,
        p_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_dense:
            u_emb0 = self.torch_model.embedding_user.weight
            i_emb0 = self.torch_model.embedding_item.weight

            r_mat = self.r_binary.clone()
            r_mat[user, hist_t] = p_vec

            deg_u = self.base_deg_u.clone()
            deg_u[user] = torch.sum(p_vec)

            deg_i = self.base_deg_i.clone()
            deg_i[hist_t] = self.base_deg_i[hist_t] - 1.0 + p_vec

            inv_u = torch.where(deg_u > 0, deg_u.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_u))
            inv_i = torch.where(deg_i > 0, deg_i.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_i))
            r_norm = r_mat * inv_u.unsqueeze(1) * inv_i.unsqueeze(0)
            r_norm_t = r_norm.t()

            u_cur, i_cur = u_emb0, i_emb0
            u_acc, i_acc = u_cur, i_cur
            for _ in range(self.torch_model.n_layers):
                u_cur, i_cur = r_norm @ i_cur, r_norm_t @ u_cur
                u_acc = u_acc + u_cur
                i_acc = i_acc + i_cur

            alpha = self.torch_model.alpha
            return u_acc[user] * alpha, i_acc * alpha

        start, end = int(self.indptr[user]), int(self.indptr[user + 1])
        weights = torch.ones(self.num_edges, dtype=torch.float32, device=self.device)
        weights[start:end] = p_vec
        final_u, final_i = self.torch_model.propagate_weighted_edges(
            self.rows_t, self.cols_t, weights, recompute_degrees=True
        )
        return final_u[user], final_i

    def optimize_retention(
        self,
        user: int,
        target_item: int,
        boundary_item: int | None = None,
        epochs: int = 20,
        lr: float = 0.15,
        lambda_graph: float = 2.0,
        beta: float = 1.0,
        l1_coeff: float = 2e-4,
        objective: str = "boundary_margin",
    ) -> tuple[np.ndarray, np.ndarray]:
        user = int(user)
        target_item = int(target_item)
        history = self.graph.user_items(user)
        if len(history) == 0:
            return history, np.empty(0, dtype=np.float64)

        hist_t = torch.from_numpy(history).to(device=self.device, dtype=torch.long)
        p_vec = torch.nn.Parameter(torch.full((len(history),), 0.89, dtype=torch.float32, device=self.device))
        optimizer = torch.optim.SGD([p_vec], lr=lr)

        for _ in range(epochs):
            optimizer.zero_grad()
            u_vec, all_i = self._forward_user_scores(user, hist_t, p_vec)
            target_score = torch.sum(u_vec * all_i[target_item])

            if objective == "boundary_margin" and boundary_item is not None:
                boundary_score = torch.sum(u_vec * all_i[int(boundary_item)])
                cf_loss = target_score - boundary_score
            else:
                cf_loss = target_score

            graph_loss = torch.mean((p_vec - 1.0) ** 2)
            l1_loss = torch.linalg.norm(p_vec, ord=1)
            loss = lambda_graph * graph_loss + beta * cf_loss + l1_coeff * l1_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_vec], max_norm=2.0)
            optimizer.step()
            with torch.no_grad():
                p_vec.clamp_(min=0.01, max=1.0)

        retention = p_vec.detach().cpu().numpy().astype(np.float64)
        return history, retention

    def explain_batch(
        self,
        triples: Sequence[tuple[int, int, int | None]],
        epochs: int = 20,
        lr: float = 0.15,
        lambda_graph: float = 2.0,
        beta: float = 1.0,
        l1_coeff: float = 2e-4,
        objective: str = "boundary_margin",
        batch_size: int = 64,
    ) -> list[np.ndarray]:
        """Optimise up to `batch_size` retention vectors jointly with batched dense propagation.

        Sparse graphs fall back to one optimisation per triple.
        """
        if not triples:
            return []
        if not self.use_dense:
            out_sparse: list[np.ndarray] = []
            for u_val, t_val, b_val in triples:
                hist, ret = self.optimize_retention(
                    u_val,
                    t_val,
                    boundary_item=b_val,
                    epochs=epochs,
                    lr=lr,
                    lambda_graph=lambda_graph,
                    beta=beta,
                    l1_coeff=l1_coeff,
                    objective=objective,
                )
                order = np.lexsort((hist, ret)) if len(hist) > 0 else np.empty(0, dtype=np.int64)
                out_sparse.append(hist[order].astype(np.int64, copy=False) if len(hist) > 0 else hist)
            return out_sparse

        dev = self.device
        u0_base = self.torch_model.embedding_user.weight
        i0_base = self.torch_model.embedding_item.weight
        alpha = self.torch_model.alpha
        results: list[np.ndarray] = []

        for c_start in range(0, len(triples), batch_size):
            chunk = triples[c_start : c_start + batch_size]
            b_len = len(chunk)
            histories = [self.graph.user_items(int(u)) for u, _, _ in chunk]
            lengths = [len(h) for h in histories]
            max_h = max(lengths) if lengths else 0
            if max_h == 0:
                results.extend(histories)
                continue

            p_mat = torch.nn.Parameter(torch.full((b_len, max_h), 0.89, dtype=torch.float32, device=dev))
            valid_mask = torch.zeros((b_len, max_h), dtype=torch.float32, device=dev)
            b_slot: list[int] = []
            k_slot: list[int] = []
            u_slot: list[int] = []
            j_slot: list[int] = []

            for row_b, ((u_val, _, _), hist) in enumerate(zip(chunk, histories)):
                h_len = len(hist)
                valid_mask[row_b, :h_len] = 1.0
                b_slot.extend([row_b] * h_len)
                k_slot.extend(range(h_len))
                u_slot.extend([int(u_val)] * h_len)
                j_slot.extend(int(x) for x in hist)

            b_slot_t = torch.tensor(b_slot, device=dev, dtype=torch.long)
            k_slot_t = torch.tensor(k_slot, device=dev, dtype=torch.long)
            u_slot_t = torch.tensor(u_slot, device=dev, dtype=torch.long)
            j_slot_t = torch.tensor(j_slot, device=dev, dtype=torch.long)
            hist_counts = valid_mask.sum(dim=1).clamp(min=1.0)

            users_b = torch.tensor([int(u) for u, _, _ in chunk], device=dev, dtype=torch.long)
            targets_b = torch.tensor([int(t) for _, t, _ in chunk], device=dev, dtype=torch.long)
            has_bound = torch.tensor(
                [1.0 if (objective == "boundary_margin" and b_id is not None) else 0.0 for _, _, b_id in chunk],
                device=dev,
                dtype=torch.float32,
            )
            bounds_b = torch.tensor(
                [int(b_id) if b_id is not None else 0 for _, _, b_id in chunk],
                device=dev,
                dtype=torch.long,
            )
            b_arange = torch.arange(b_len, device=dev, dtype=torch.long)

            for _ in range(epochs):
                if p_mat.grad is not None:
                    p_mat.grad.zero_()

                r_batch = self.r_binary.unsqueeze(0).expand(b_len, -1, -1).clone()
                r_batch[b_slot_t, u_slot_t, j_slot_t] = p_mat[b_slot_t, k_slot_t]

                deg_u = r_batch.sum(dim=2)
                deg_i = r_batch.sum(dim=1)
                inv_u = torch.where(deg_u > 0, deg_u.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_u))
                inv_i = torch.where(deg_i > 0, deg_i.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_i))
                r_norm = r_batch * inv_u.unsqueeze(2) * inv_i.unsqueeze(1)
                r_norm_t = r_norm.transpose(1, 2)

                u_cur = u0_base.unsqueeze(0).expand(b_len, -1, -1)
                i_cur = i0_base.unsqueeze(0).expand(b_len, -1, -1)
                u_acc = u_cur.clone()
                i_acc = i_cur.clone()
                for _ in range(self.torch_model.n_layers):
                    u_cur, i_cur = torch.bmm(r_norm, i_cur), torch.bmm(r_norm_t, u_cur)
                    u_acc = u_acc + u_cur
                    i_acc = i_acc + i_cur

                u_sel = u_acc[b_arange, users_b] * alpha
                t_sel = i_acc[b_arange, targets_b] * alpha
                b_sel = i_acc[b_arange, bounds_b] * alpha

                t_scores = torch.sum(u_sel * t_sel, dim=1)
                b_scores = torch.sum(u_sel * b_sel, dim=1)
                cf_vec = t_scores - has_bound * b_scores

                graph_vec = torch.sum(((p_mat - 1.0) ** 2) * valid_mask, dim=1) / hist_counts
                l1_vec = torch.sum(torch.abs(p_mat) * valid_mask, dim=1)
                loss = torch.sum(lambda_graph * graph_vec + beta * cf_vec + l1_coeff * l1_vec)
                loss.backward()

                with torch.no_grad():
                    assert p_mat.grad is not None
                    g_masked = p_mat.grad * valid_mask
                    g_norms = torch.linalg.norm(g_masked, ord=2, dim=1, keepdim=True).clamp(min=1e-12)
                    clip_coef = torch.clamp(2.0 / g_norms, max=1.0)
                    p_mat.sub_(lr * g_masked * clip_coef)
                    p_mat.clamp_(min=0.01, max=1.0)

            ret_np = p_mat.detach().cpu().numpy()
            for row_b, hist in enumerate(histories):
                h_len = len(hist)
                if h_len == 0:
                    results.append(hist)
                    continue
                vals = ret_np[row_b, :h_len].astype(np.float64)
                order = np.lexsort((hist, vals))
                results.append(hist[order].astype(np.int64, copy=False))

        return results


def explain_cosrec(
    model: TorchLightGCN | LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    top_k: int = 20,
    epochs: int = 20,
    lr: float = 0.15,
    lambda_graph: float = 2.0,
    beta: float = 1.0,
    objective: str = "boundary_margin",
    base_scores: np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
    context: CoSRecContext | None = None,
) -> np.ndarray:
    """Order N_u by ascending learned retention (lowest retention removed first)."""
    ctx = context if context is not None else CoSRecContext(model, graph)
    user = int(user)
    target_item = int(target_item)

    boundary_item: int | None = None
    if objective == "boundary_margin":
        scores_g = ctx.numpy_model.scores(graph, user) if base_scores is None else base_scores
        cand_mask = graph.candidate_mask(user) if candidate_mask is None else candidate_mask
        top_kp1 = LightGCN.top_k(scores_g, k=top_k + 1, candidate_mask=cand_mask)
        if len(top_kp1) > top_k:
            boundary_item = int(top_kp1[top_k])
        elif len(top_kp1) > 1:
            boundary_item = int(top_kp1[-1])

    history, retention = ctx.optimize_retention(
        user=user,
        target_item=target_item,
        boundary_item=boundary_item,
        epochs=epochs,
        lr=lr,
        lambda_graph=lambda_graph,
        beta=beta,
        objective=objective,
    )
    if len(history) == 0:
        return history

    order = np.lexsort((history, retention))
    return history[order].astype(np.int64, copy=False)
