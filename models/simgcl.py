"""SimGCL (Yu et al., SIGIR 2022).

Junliang Yu, Hongzhi Yin, Xin Xia, Tong Chen, Lizhen Cui, Quoc Viet Hung Nguyen.
"Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for Recommendation."

SimGCL uses LightGCN propagation at inference time, so `models.lightgcn.LightGCN` and the Eq. 3
decomposition apply unchanged. Only training differs: an InfoNCE loss between two views
propagated with noise Delta^(l) = eps * normalize(U(0, 1)^d) * sign(E^(l)).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.torch_lightgcn import TorchLightGCN, _FixedCSRMatmul


class TorchSimGCL(TorchLightGCN):
    """LightGCN encoder trained with BPR plus the SimGCL contrastive loss."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        init_std: float = 0.1,
        eps: float = 0.1,
        cl_rate: float = 0.2,
        temperature: float = 0.2,
        seed: int | None = 2020,
    ):
        super().__init__(
            n_users=n_users,
            n_items=n_items,
            emb_dim=emb_dim,
            n_layers=n_layers,
            init_std=init_std,
            seed=seed,
        )
        self.eps = float(eps)
        self.cl_rate = float(cl_rate)
        self.temperature = float(temperature)

    def propagate_perturbed(
        self,
        norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate with SimGCL noise added at layers 1..L; returns the mean of those layers."""
        if not isinstance(norm_adj, tuple) and not norm_adj.is_sparse and norm_adj.shape == (self.n_users, self.n_items):
            u_emb = self.embedding_user.weight
            i_emb = self.embedding_item.weight
            r_t = norm_adj.t()
            u_views_d: list[torch.Tensor] = []
            i_views_d: list[torch.Tensor] = []
            for _ in range(self.n_layers):
                u_next, i_next = norm_adj @ i_emb, r_t @ u_emb
                if self.eps > 0.0:
                    u_emb = u_next + F.normalize(torch.rand_like(u_next), p=2, dim=1) * torch.sign(u_next) * self.eps
                    i_emb = i_next + F.normalize(torch.rand_like(i_next), p=2, dim=1) * torch.sign(i_next) * self.eps
                else:
                    u_emb, i_emb = u_next, i_next
                u_views_d.append(u_emb)
                i_views_d.append(i_emb)
            return torch.stack(u_views_d, dim=1).mean(dim=1), torch.stack(i_views_d, dim=1).mean(dim=1)

        if isinstance(norm_adj, tuple):
            r_csr, r_t_csr = norm_adj
            u_emb = self.embedding_user.weight
            i_emb = self.embedding_item.weight
            u_views: list[torch.Tensor] = []
            i_views: list[torch.Tensor] = []

            for _ in range(self.n_layers):
                u_next = _FixedCSRMatmul.apply(r_csr, r_t_csr, i_emb)
                i_next = _FixedCSRMatmul.apply(r_t_csr, r_csr, u_emb)

                if self.eps > 0.0:
                    u_noise = F.normalize(torch.rand_like(u_next), p=2, dim=1) * torch.sign(u_next) * self.eps
                    i_noise = F.normalize(torch.rand_like(i_next), p=2, dim=1) * torch.sign(i_next) * self.eps
                    u_emb = u_next + u_noise
                    i_emb = i_next + i_noise
                else:
                    u_emb, i_emb = u_next, i_next
                u_views.append(u_emb)
                i_views.append(i_emb)

            return torch.stack(u_views, dim=1).mean(dim=1), torch.stack(i_views, dim=1).mean(dim=1)

        all_emb = torch.cat([self.embedding_user.weight, self.embedding_item.weight], dim=0)
        views: list[torch.Tensor] = []
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(norm_adj, all_emb)
            noise = F.normalize(torch.rand_like(all_emb), p=2, dim=1) * torch.sign(all_emb) * self.eps
            all_emb = all_emb + noise
            views.append(all_emb)
        combined = torch.stack(views, dim=1).mean(dim=1)
        return combined[: self.n_users], combined[self.n_users :]

    def _infonce_loss(self, view1: torch.Tensor, view2: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        unique_idx = torch.unique(indices)
        z1 = F.normalize(view1[unique_idx], p=2, dim=1)
        z2 = F.normalize(view2[unique_idx], p=2, dim=1)
        logits = (z1 @ z2.t()) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)

    def simgcl_loss(
        self,
        norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
        l2_weight: float = 1e-4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute L_BPR + lambda_L2 * ||E^(0)||^2 + lambda_cl * (InfoNCE_U + InfoNCE_I)."""
        bpr_total, mf_loss, _ = self.bpr_loss(norm_adj, users, pos_items, neg_items, l2_weight=l2_weight)

        u_v1, i_v1 = self.propagate_perturbed(norm_adj)
        u_v2, i_v2 = self.propagate_perturbed(norm_adj)
        cl_u = self._infonce_loss(u_v1, u_v2, users)
        cl_i = self._infonce_loss(i_v1, i_v2, pos_items)
        cl_loss = cl_u + cl_i

        total = bpr_total + self.cl_rate * cl_loss
        return total, mf_loss, cl_loss
