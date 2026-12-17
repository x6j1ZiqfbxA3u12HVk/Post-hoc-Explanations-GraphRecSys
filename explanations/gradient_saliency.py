"""Gradient saliency baseline: order N_u by d(y_hat_{ui}) / d(A_{uj}).

Small graphs use dense propagation; larger graphs use sparse edge-list propagation.
"""
from __future__ import annotations

import numpy as np
import torch

from models.lightgcn import Graph, LightGCN
from models.torch_lightgcn import TorchLightGCN


class GradientSaliencyContext:
    """Graph tensors reused across gradient saliency computations."""

    def __init__(
        self,
        model: TorchLightGCN | LightGCN,
        graph: Graph,
        recompute_degrees: bool = True,
    ):
        if isinstance(model, LightGCN):
            self.torch_model = TorchLightGCN.from_numpy_model(model)
        else:
            self.torch_model = model
        self.torch_model.eval()
        for param in self.torch_model.parameters():
            param.requires_grad_(False)

        self.graph = graph
        self.recompute_degrees = recompute_degrees
        self.use_dense = (graph.n_users * graph.n_items) <= 4_000_000

        if self.use_dense:
            self.r_binary = torch.from_numpy(graph.R.toarray()).float()
            self.base_deg_u = torch.from_numpy(graph.user_degrees()).float()
            self.base_deg_i = torch.from_numpy(graph.item_degrees()).float()
            self.base_r_norm = torch.from_numpy(graph.bipartite_norm().toarray()).float()
        else:
            self.indptr = graph.R.indptr
            self.num_edges = int(graph.num_edges)
            self.rows_t = torch.from_numpy(graph.rows).long()
            self.cols_t = torch.from_numpy(graph.cols).long()
            self.fixed_deg_u = torch.from_numpy(graph.user_degrees()).float()
            self.fixed_deg_i = torch.from_numpy(graph.item_degrees()).float()

    def gradients_for_user(
        self,
        user: int,
        target_items: list[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gradients d(y_hat_{ui}) / d(w_{uj}) for each target item i of `user`."""
        user = int(user)
        history = self.graph.user_items(user)
        if len(history) == 0:
            return history, np.empty((len(target_items), 0), dtype=np.float64)

        w_u = torch.ones(len(history), dtype=torch.float32, requires_grad=True)

        if self.use_dense:
            hist_t = torch.from_numpy(history).long()
            u_emb0 = self.torch_model.embedding_user.weight
            i_emb0 = self.torch_model.embedding_item.weight
            alpha = self.torch_model.alpha

            if self.recompute_degrees:
                r_mat = self.r_binary.clone()
                r_mat[user, hist_t] = w_u

                deg_u = self.base_deg_u.clone()
                deg_u[user] = torch.sum(w_u)

                deg_i = self.base_deg_i.clone()
                deg_i[hist_t] = self.base_deg_i[hist_t] - 1.0 + w_u

                inv_u = torch.where(deg_u > 0, deg_u.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_u))
                inv_i = torch.where(deg_i > 0, deg_i.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_i))
                r_norm = r_mat * inv_u.unsqueeze(1) * inv_i.unsqueeze(0)
            else:
                r_norm = self.base_r_norm.clone()
                r_norm[user, hist_t] = self.base_r_norm[user, hist_t] * w_u

            r_norm_t = r_norm.t()
            u_cur, i_cur = u_emb0, i_emb0
            u_acc, i_acc = u_cur, i_cur
            for _ in range(self.torch_model.n_layers):
                u_cur, i_cur = r_norm @ i_cur, r_norm_t @ u_cur
                u_acc = u_acc + u_cur
                i_acc = i_acc + i_cur

            final_u = u_acc[user] * alpha
            final_i = i_acc * alpha
        else:
            start, end = int(self.indptr[user]), int(self.indptr[user + 1])
            weights = torch.ones(self.num_edges, dtype=torch.float32)
            weights[start:end] = w_u
            all_u, final_i = self.torch_model.propagate_weighted_edges(
                self.rows_t,
                self.cols_t,
                weights,
                recompute_degrees=self.recompute_degrees,
                fixed_deg_u=self.fixed_deg_u,
                fixed_deg_i=self.fixed_deg_i,
            )
            final_u = all_u[user]

        grads_out = np.empty((len(target_items), len(history)), dtype=np.float64)
        for idx, t_item in enumerate(target_items):
            score = torch.sum(final_u * final_i[int(t_item)])
            retain = idx < (len(target_items) - 1)
            (g_w,) = torch.autograd.grad(score, w_u, retain_graph=retain, create_graph=False)
            grads_out[idx] = g_w.detach().cpu().numpy().astype(np.float64)

        return history, grads_out


def explain_gradient_saliency(
    model: TorchLightGCN | LightGCN,
    graph: Graph,
    user: int,
    target_item: int,
    unsigned: bool = False,
    recompute_degrees: bool = True,
    context: GradientSaliencyContext | None = None,
) -> np.ndarray:
    """Order N_u descending by d(y_hat_{ui}) / d(A_{uj}) (or |grad| if `unsigned=True`)."""
    ctx = (
        context
        if context is not None
        else GradientSaliencyContext(model, graph, recompute_degrees=recompute_degrees)
    )
    history, grads_mat = ctx.gradients_for_user(int(user), [int(target_item)])
    if len(history) == 0:
        return history

    grads = grads_mat[0]
    saliency = np.abs(grads) if unsigned else grads
    order = np.lexsort((history, -saliency))
    return history[order].astype(np.int64, copy=False)
