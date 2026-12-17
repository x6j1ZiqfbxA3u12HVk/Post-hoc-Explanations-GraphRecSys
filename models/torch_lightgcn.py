"""PyTorch LightGCN following LightGCN-PyTorch (commit 947ca2b).

Provides BPR training with layer-0 L2 regularisation, propagation over sparse or dense
normalised adjacency, differentiable edge-weighted propagation (used by Gradient Saliency, CoSRec
and GNNExplainer), and conversion to and from `models.lightgcn.LightGCN`.
"""
from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.lightgcn import Graph, LightGCN


class _FixedCSRMatmul(torch.autograd.Function):
    """SpMM with a fixed CSR matrix R whose backward pass uses a precomputed CSR R^T."""

    @staticmethod
    def forward(ctx, r_csr: torch.Tensor, r_t_csr: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ctx.r_t_csr = r_t_csr
        return torch.sparse.mm(r_csr, x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_x = torch.sparse.mm(ctx.r_t_csr, grad_output.contiguous())
        return None, None, grad_x


def build_torch_bipartite_csr(
    graph: Graph,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (R~, R~^T) as torch CSR tensors for `_FixedCSRMatmul`."""
    r_csr_np = graph.bipartite_norm().tocsr()
    r_t_csr_np = r_csr_np.T.tocsr()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")
        r_csr = torch.sparse_csr_tensor(
            torch.from_numpy(r_csr_np.indptr.astype(np.int64)),
            torch.from_numpy(r_csr_np.indices.astype(np.int64)),
            torch.from_numpy(r_csr_np.data),
            size=r_csr_np.shape,
            dtype=dtype,
            device=device,
        )
        r_t_csr = torch.sparse_csr_tensor(
            torch.from_numpy(r_t_csr_np.indptr.astype(np.int64)),
            torch.from_numpy(r_t_csr_np.indices.astype(np.int64)),
            torch.from_numpy(r_t_csr_np.data),
            size=r_t_csr_np.shape,
            dtype=dtype,
            device=device,
        )
    return r_csr, r_t_csr


def build_torch_bipartite_norm(
    graph: Graph,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dense normalised bipartite block R~ = D_U^-1/2 R D_I^-1/2 of shape (|U|, |I|).

    For small graphs such as MovieLens 100K, dense products are faster than sparse COO.
    """
    adj = graph.norm_adj()
    r_tilde = adj[: graph.n_users, graph.n_users :].toarray()
    return torch.from_numpy(r_tilde).to(device=device, dtype=dtype)


def build_torch_norm_adj(
    graph: Graph,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert `graph.norm_adj()` into a coalesced PyTorch sparse COO tensor."""
    coo = graph.norm_adj().tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col])).to(dtype=torch.long, device=device)
    values = torch.from_numpy(coo.data).to(dtype=dtype, device=device)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")
        return torch.sparse_coo_tensor(
            indices, values, size=coo.shape, device=device, dtype=dtype
        ).coalesce()


class TorchLightGCN(nn.Module):
    """Trainable and differentiable LightGCN encoder."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        init_std: float = 0.1,
        seed: int | None = 2020,
    ):
        super().__init__()
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.emb_dim = int(emb_dim)
        self.n_layers = int(n_layers)

        if seed is not None:
            torch.manual_seed(seed)

        self.embedding_user = nn.Embedding(self.n_users, self.emb_dim)
        self.embedding_item = nn.Embedding(self.n_items, self.emb_dim)
        nn.init.normal_(self.embedding_user.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.embedding_item.weight, mean=0.0, std=init_std)

    @property
    def alpha(self) -> float:
        return 1.0 / (self.n_layers + 1)

    def propagate(
        self,
        norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """LightGCN propagation (`computer()` in LightGCN-PyTorch).

        Accepts:
        - a `(r_csr, r_t_csr)` pair from `build_torch_bipartite_csr`,
        - dense `(n_users, n_items)` bipartite block R~, or
        - full `(n_users + n_items, n_users + n_items)` sparse adjacency A~.
        """
        if isinstance(norm_adj, tuple):
            r_csr, r_t_csr = norm_adj
            u_emb = self.embedding_user.weight
            i_emb = self.embedding_item.weight
            u_acc = u_emb
            i_acc = i_emb
            for _ in range(self.n_layers):
                u_emb, i_emb = (
                    _FixedCSRMatmul.apply(r_csr, r_t_csr, i_emb),
                    _FixedCSRMatmul.apply(r_t_csr, r_csr, u_emb),
                )
                u_acc = u_acc + u_emb
                i_acc = i_acc + i_emb
            alpha = self.alpha
            return u_acc * alpha, i_acc * alpha

        if not norm_adj.is_sparse and norm_adj.shape == (self.n_users, self.n_items):
            u_emb = self.embedding_user.weight
            i_emb = self.embedding_item.weight
            r_t = norm_adj.t()
            u_acc = u_emb
            i_acc = i_emb
            for _ in range(self.n_layers):
                u_emb, i_emb = norm_adj @ i_emb, r_t @ u_emb
                u_acc = u_acc + u_emb
                i_acc = i_acc + i_emb
            alpha = self.alpha
            return u_acc * alpha, i_acc * alpha

        all_emb = torch.cat([self.embedding_user.weight, self.embedding_item.weight], dim=0)
        layers = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(norm_adj, all_emb)
            layers.append(all_emb)
        final_emb = torch.stack(layers, dim=1).mean(dim=1)
        return final_emb[: self.n_users], final_emb[self.n_users :]

    def propagate_weighted_edges(
        self,
        rows: torch.Tensor,
        cols: torch.Tensor,
        edge_weights: torch.Tensor,
        recompute_degrees: bool = True,
        fixed_deg_u: torch.Tensor | None = None,
        fixed_deg_i: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable propagation over edges (rows[e], cols[e]) with weights w[e].

        When `recompute_degrees=True`, node degrees d_u = sum_{j} w_{uj} and d_j = sum_{u} w_{uj}
        depend differentiably on `edge_weights`, matching D(w)^-1/2 A(w) D(w)^-1/2.
        """
        u_emb0 = self.embedding_user.weight
        i_emb0 = self.embedding_item.weight
        dtype = edge_weights.dtype
        device = edge_weights.device

        u_emb = u_emb0.to(dtype=dtype)
        i_emb = i_emb0.to(dtype=dtype)

        if recompute_degrees:
            deg_u = torch.zeros(self.n_users, dtype=dtype, device=device)
            deg_i = torch.zeros(self.n_items, dtype=dtype, device=device)
            deg_u.scatter_add_(0, rows, edge_weights)
            deg_i.scatter_add_(0, cols, edge_weights)
        else:
            if fixed_deg_u is None or fixed_deg_i is None:
                raise ValueError("fixed_deg_u and fixed_deg_i must be provided when recompute_degrees=False")
            deg_u = fixed_deg_u.to(dtype=dtype, device=device)
            deg_i = fixed_deg_i.to(dtype=dtype, device=device)

        inv_sqrt_u = torch.where(deg_u > 0, deg_u.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_u))
        inv_sqrt_i = torch.where(deg_i > 0, deg_i.clamp(min=1e-12).rsqrt(), torch.zeros_like(deg_i))
        norm_w = (edge_weights * inv_sqrt_u[rows] * inv_sqrt_i[cols]).unsqueeze(1)

        u_layers = [u_emb]
        i_layers = [i_emb]
        for _ in range(self.n_layers):
            next_u = torch.zeros_like(u_emb)
            next_i = torch.zeros_like(i_emb)
            next_u.index_add_(0, rows, i_emb[cols] * norm_w)
            next_i.index_add_(0, cols, u_emb[rows] * norm_w)
            u_emb, i_emb = next_u, next_i
            u_layers.append(u_emb)
            i_layers.append(i_emb)

        final_u = torch.stack(u_layers, dim=1).mean(dim=1)
        final_i = torch.stack(i_layers, dim=1).mean(dim=1)
        return final_u, final_i

    def bpr_loss(
        self,
        norm_adj: torch.Tensor,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        l2_weight: float = 1e-4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """BPR loss plus batch L2 regularisation of the layer-0 embeddings, as in LightGCN."""
        users_emb, items_emb = self.propagate(norm_adj)
        u_e = users_emb[users]
        pos_e = items_emb[pos_items]
        neg_e = items_emb[neg_items]

        pos_scores = torch.sum(u_e * pos_e, dim=1)
        neg_scores = torch.sum(u_e * neg_e, dim=1)
        mf_loss = torch.mean(F.softplus(neg_scores - pos_scores))

        u_e0 = self.embedding_user(users)
        pos_e0 = self.embedding_item(pos_items)
        neg_e0 = self.embedding_item(neg_items)
        reg_loss = 0.5 * (
            u_e0.norm(2).pow(2) + pos_e0.norm(2).pow(2) + neg_e0.norm(2).pow(2)
        ) / float(len(users))

        total_loss = mf_loss + l2_weight * reg_loss
        return total_loss, mf_loss, reg_loss

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        device: torch.device | str = "cpu",
    ) -> "TorchLightGCN":
        model = cls(n_users=n_users, n_items=n_items, emb_dim=emb_dim, n_layers=n_layers, seed=None)
        sd = torch.load(path, map_location=device, weights_only=True)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd)
        model.to(device)
        model.eval()
        return model

    @classmethod
    def from_numpy_model(cls, numpy_model: LightGCN) -> "TorchLightGCN":
        emb_dim = numpy_model.E0.shape[1]
        model = cls(
            n_users=numpy_model.n_users,
            n_items=numpy_model.n_items,
            emb_dim=emb_dim,
            n_layers=numpy_model.L,
            seed=None,
        )
        with torch.no_grad():
            e0 = torch.from_numpy(numpy_model.E0).to(model.embedding_user.weight.dtype)
            model.embedding_user.weight.copy_(e0[: numpy_model.n_users])
            model.embedding_item.weight.copy_(e0[numpy_model.n_users :])
        model.eval()
        return model

    def to_numpy_model(self) -> LightGCN:
        with torch.no_grad():
            users = self.embedding_user.weight.detach().cpu().numpy()
            items = self.embedding_item.weight.detach().cpu().numpy()
        return LightGCN(np.vstack([users, items]), self.n_users, self.n_items, n_layers=self.n_layers)
