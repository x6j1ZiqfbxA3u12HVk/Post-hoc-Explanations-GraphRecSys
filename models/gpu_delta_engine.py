"""Multi-user batched form of the low-rank edge-deletion scorer.

Uses the same update as `models.lowrank_perturbation.UserDeltaEngine`. The Krylov columns
A^s e_x it needs do not depend on the explained user: they are entries of the powers A^s, which
for a bipartite graph split by parity into

    PI[s]  = (A^s)[items, items]        (even s)
    PU[s]  = (A^s)[users, items]        (odd s)
    PUU[s] = diag (A^s)[users, users]   (even s)

These are computed once per graph. Any batch of (user u_b, deletion set S_b subset N_{u_b},
target t_b) is then scored with gathers and small batched products, and only the rank, exit
margin and target score are returned.

Scores equal `LightGCN.scores(graph.without_edges(u_b, S_b), u_b)` up to float64 summation
order. Intended for graphs small enough to hold dense |I| x |I| matrices on the device.
"""
from __future__ import annotations

from typing import Sequence

import time

import numpy as np
import torch


MAX_BATCH_ROWS = 4096


class GPUDeltaEngine:
    """Batched edge-deletion scorer for graphs whose dense item-item powers fit in memory."""

    def __init__(
        self,
        model,
        graph,
        device: str | torch.device | None = None,
        max_chunk_bytes: int = 512 << 20,
        dtype: torch.dtype = torch.float64,
    ):
        """`dtype=torch.float64` is exact. `torch.float32` (score error around 1e-6) is meant for
        search only; reported metrics are re-scored in float64."""
        dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device = dev
        self.graph = graph
        self.nU, self.nI = graph.n_users, graph.n_items
        self.L = int(model.L)
        self.alpha = float(model.alpha)
        self.max_chunk_bytes = int(max_chunk_bytes)
        f64 = torch.float64
        L, nU, nI = self.L, self.nU, self.nI

        R = torch.from_numpy(graph.bipartite_norm().toarray()).to(dev, f64)
        # Item seeds: columns A^s e_j for all items j (PI on even s, PU on odd s).
        self.PI = torch.zeros((L + 1, nI, nI), dtype=f64, device=dev)
        self.PU = torch.zeros((L + 1, nU, nI), dtype=f64, device=dev)
        cur = torch.eye(nI, dtype=f64, device=dev)
        self.PI[0] = cur
        side = "item"
        for p in range(1, L + 1):
            if side == "item":
                cur, side = R @ cur, "user"
                self.PU[p] = cur
            else:
                cur, side = R.T @ cur, "item"
                self.PI[p] = cur
        # User seeds: only diag (A^s)[u, u] (even s) is needed; off-diagonals come from PU by symmetry.
        self.PUU = torch.zeros((L + 1, nU), dtype=f64, device=dev)
        self.PUU[0] = 1.0
        cu = torch.eye(nU, dtype=f64, device=dev)
        side = "user"
        for p in range(1, L + 1):
            if side == "user":
                cu, side = R.T @ cu, "item"
            else:
                cu, side = R @ cu, "user"
                self.PUU[p] = torch.diagonal(cu)
        del cu, cur

        layers = model.layer_embeddings(graph)
        self.E = torch.from_numpy(np.stack(layers, 0)).to(dev, f64)  # (L+1, nN, d)
        self.e_final = self.E.sum(0) * self.alpha
        self.e_items = self.e_final[nU:].contiguous()
        self.deg_u = torch.from_numpy(graph.user_degrees()).to(dev, f64)
        self.deg_i = torch.from_numpy(graph.item_degrees()).to(dev, f64)
        self.hist_mask = torch.from_numpy(graph.R.toarray() > 0).to(dev)
        self.item_idx = torch.arange(nI, device=dev)
        mask = np.zeros((2, L, L + 1))
        for pw in range(2):
            for t in range(L):
                for sp in range(L - t):
                    if sp + pw <= L:
                        mask[pw, t, sp + pw] = 1.0
        self.pow_mask = torch.from_numpy(mask).to(dev, f64)
        self.dtype = dtype
        self._mask_k: dict[int, torch.Tensor] = {}
        if dtype != f64:
            for name in ("PI", "PU", "PUU", "E", "e_final", "e_items", "deg_u", "deg_i", "pow_mask"):
                setattr(self, name, getattr(self, name).to(dtype).contiguous())
        # Interleaved [E^t, E^{t+1}] per node so the recursion inputs are a single gather.
        self.EE = torch.stack([self.E[:-1], self.E[1:]], dim=2).contiguous()  # (L, nN, 2, d)
        self._h_index: dict[int, tuple[torch.Tensor, ...]] = {}
        if dev.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def warmup(self, n_competitors: int = 50, widths: Sequence[int] = (1, 2, 3, 5, 8, 12)) -> float:
        """Load the GPU kernels for the batch shapes used by the search, using random inputs.

        Returns the elapsed seconds."""
        t0 = time.perf_counter()
        g = torch.Generator(device="cpu").manual_seed(0)
        for rows in (64, 1024, MAX_BATCH_ROWS):
            u = torch.randint(0, self.nU, (rows,), generator=g).to(self.device)
            cols = torch.randint(0, self.nI, (rows, n_competitors + 1), generator=g).to(self.device)
            base = torch.zeros(cols.shape, dtype=torch.float64, device=self.device)
            for w in widths:
                S = torch.randint(0, self.nI, (rows, w), generator=g).to(self.device)
                self.keys_padded(u, S, cols[:, 0], 20, cols=cols, base_cols=base if self.dtype != torch.float64 else None)
        # On ROCm, sort/argsort/nonzero/topk kernels are loaded per size class.
        for n in (10**3, 10**4, 10**5, 10**6):
            x = torch.randint(0, 2**62, (n,), generator=g).to(self.device)
            torch.argsort(x)
            torch.nonzero(x > 0)
            for cols_ in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                if n // cols_ >= 1:
                    x2 = x[: (n // cols_) * cols_].view(-1, cols_)
                    torch.sort(x2, dim=1, stable=True)
                    x2f = x2.to(torch.float64)
                    for kk in (1, 3, 5, 20):
                        if kk <= cols_:
                            torch.topk(x2f, kk, dim=1)
                    x2f.max(dim=1)
                    torch.nonzero(x2 > 0, as_tuple=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    def rank_margin(
        self,
        users: Sequence[int],
        subsets: Sequence[Sequence[int]],
        targets: Sequence[int],
        top_k: int,
        return_scores: bool = False,
    ):
        """(rank, exit margin, target score) of t_b among I_{u_b} on G_{-S_b} for every b.

        rank   = 1-based candidate rank (ties broken by ascending item ID, as `LightGCN.rank`)
        margin = s_t - (K-th largest score among the other candidates of u_b)
        Deletion sets must be subsets of the users' training histories.
        """
        n = len(subsets)
        rank = np.empty(n, dtype=np.int64)
        margin = np.empty(n, dtype=np.float64)
        tscore = np.empty(n, dtype=np.float64)
        scores_out = np.empty((n, self.nI), dtype=np.float64) if return_scores else None
        by_m: dict[int, list[int]] = {}
        for i, s in enumerate(subsets):
            by_m.setdefault(len(s), []).append(i)
        for m, idx in by_m.items():
            per_row = max(1, (m + 2) * self.nI * 8 * 3)
            chunk = min(MAX_BATCH_ROWS, max(64, self.max_chunk_bytes // per_row))
            for c0 in range(0, len(idx), chunk):
                ids = idx[c0 : c0 + chunk]
                u = torch.tensor([users[i] for i in ids], device=self.device, dtype=torch.long)
                t = torch.tensor([targets[i] for i in ids], device=self.device, dtype=torch.long)
                S = torch.tensor([list(subsets[i]) for i in ids], device=self.device, dtype=torch.long).reshape(len(ids), m)
                with torch.no_grad():
                    sc = self._scores(u, S)
                r, mg, ts = self._rank_margin(sc, u, t, int(top_k))
                rank[ids] = r.cpu().numpy()
                margin[ids] = mg.cpu().numpy()
                tscore[ids] = ts.cpu().numpy()
                if return_scores:
                    scores_out[ids] = sc.cpu().numpy()
        if return_scores:
            return rank, margin, tscore, scores_out
        return rank, margin, tscore

    def scores(self, users: Sequence[int], subsets: Sequence[Sequence[int]]) -> np.ndarray:
        """Full score vectors, for tests and diagnostics."""
        return self.rank_margin(users, subsets, [0] * len(subsets), 1, return_scores=True)[3]

    def _rank_margin(self, sc: torch.Tensor, u: torch.Tensor, t: torch.Tensor, k: int):
        B = sc.shape[0]
        ar = torch.arange(B, device=self.device)
        others = ~self.hist_mask[u]
        others[ar, t] = False
        st = sc[ar, t]
        higher = ((sc > st[:, None]) & others).sum(1)
        ties = ((sc == st[:, None]) & others & (self.item_idx[None, :] < t[:, None])).sum(1)
        masked = sc.masked_fill(~others, float("-inf"))
        kk = min(k, self.nI)
        kth = torch.topk(masked, kk, dim=1).values[:, -1]
        return 1 + higher + ties, st - kth, st

    @torch.no_grad()
    def keys_padded(
        self,
        u: torch.Tensor,
        S: torch.Tensor,
        t: torch.Tensor,
        top_k: int,
        cols: torch.Tensor | None = None,
        base_cols: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate padded deletion sets S (n, m); entries < 0 are empty slots.

        With `cols` (n, C) only those columns are scored: column 0 is the target and the rest
        are the competitors considered by the search.

        Returns (composite key, rank, margin, target score) as device tensors. The composite key
        orders sets lexicographically by (exited Top-K, post-exit rank, -exit margin):
            key = 1e7 * exited + 1e3 * rank * exited + clip(-margin, -499, 499).
        """
        n = S.shape[0]
        keys = torch.empty(n, dtype=torch.float64, device=self.device)
        ranks = torch.empty(n, dtype=torch.long, device=self.device)
        margins = torch.empty(n, dtype=torch.float64, device=self.device)
        tscores = torch.empty(n, dtype=torch.float64, device=self.device)
        if n == 0:
            return keys, ranks, margins, tscores
        # Width trimming (exact, since the update does not depend on slot order). Valid slots are
        # moved to the front of each row, rows are sorted by their true size, and each chunk is
        # evaluated at its own maximum size instead of the padded width m.
        cnt = (S >= 0).sum(1)
        order = torch.argsort(cnt)
        S_c = torch.sort(S[order], dim=1, descending=True).values
        cnt_sorted = cnt[order].cpu().numpy()
        width = self.nI if cols is None else cols.shape[1]
        c0 = 0
        while c0 < n:
            # Chunk size from the widest row it may contain (rows are sorted by size).
            w_hi = max(1, int(cnt_sorted[min(n, c0 + MAX_BATCH_ROWS) - 1]))
            per_row = max(1, ((w_hi + 3) * width + (2 * w_hi + 2) ** 2 * 3 + (2 * w_hi + 2) * 64 * 8) * 8 * 2)
            chunk = min(MAX_BATCH_ROWS, max(64, self.max_chunk_bytes // per_row))
            c1 = min(n, c0 + chunk)
            w = max(1, int(cnt_sorted[c1 - 1]))
            idx = order[c0:c1]
            Sc = S_c[c0:c1, :w]
            if cols is None:
                sc = self._scores(u[idx], Sc)
                r, mg, st = self._rank_margin(sc, u[idx], t[idx], int(top_k))
            else:
                sc = self._scores(u[idx], Sc, cols=cols[idx], base_cols=None if base_cols is None else base_cols[idx])
                r, mg, st = self._rank_margin_cols(sc, cols[idx], int(top_k))
            ex = (r > top_k).to(torch.float64)
            keys[idx] = 1e7 * ex + 1e3 * ex * r.to(torch.float64) + torch.clamp(-mg.to(torch.float64), -499.0, 499.0)
            ranks[idx] = r
            margins[idx] = mg.to(torch.float64)
            tscores[idx] = st.to(torch.float64)
            c0 = c1
        return keys, ranks, margins, tscores

    def _rank_margin_cols(self, sc: torch.Tensor, cols: torch.Tensor, k: int):
        st = sc[:, 0]
        oth_sc = sc[:, 1:]
        oth_id = cols[:, 1:]
        t = cols[:, 0:1]
        higher = (oth_sc > st[:, None]).sum(1)
        ties = ((oth_sc == st[:, None]) & (oth_id < t)).sum(1)
        kk = min(k, oth_sc.shape[1])
        kth = torch.topk(oth_sc, kk, dim=1).values[:, -1]
        return 1 + higher + ties, st - kth, st

    def _scores(
        self,
        u: torch.Tensor,
        S_in: torch.Tensor,
        cols: torch.Tensor | None = None,
        base_cols: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scores of all items on G_{-S} for padded S (negative entries are empty slots).

        An empty slot gets c = 1 and rho = 0, which makes every rank-1 term it owns vanish
        exactly, so padded and unpadded sets give identical results.
        """
        B, m = S_in.shape
        L, nU = self.L, self.nU
        if m == 0:
            S_in = torch.full((B, 1), -1, dtype=torch.long, device=self.device)
            m = 1
        valid = S_in >= 0
        S = S_in.clamp(min=0)
        nb = 2 + 2 * m
        du = self.deg_u[u]
        new_du = du - valid.sum(1).to(self.dtype)
        r = torch.where(new_du > 0, torch.sqrt(du / new_du.clamp(min=1.0)), torch.zeros_like(du))[:, None]
        dj = self.deg_i[S]
        c = torch.where(dj > 1, torch.sqrt(dj / (dj - 1).clamp(min=1.0)), torch.zeros_like(dj))
        c = torch.where(valid, c, torch.ones_like(c))
        rho = torch.where(valid, 1.0 / torch.sqrt(du[:, None] * dj), torch.zeros_like(dj))
        # Node-level Gram (A^p)[x_a, x_c] for p = 0..L, nodes = [u, j_1..j_m].
        G_ii = self.PI[:, S[:, :, None], S[:, None, :]]  # (L+1, B, m, m)
        G_ui = self.PU[:, u[:, None], S]                   # (L+1, B, m)
        G_uu = self.PUU[:, u]                              # (L+1, B)
        Gf = torch.cat(
            [torch.cat([G_uu[:, :, None, None], G_ui[:, :, None, :]], dim=3),
             torch.cat([G_ui[:, :, :, None], G_ii], dim=3)],
            dim=2,
        )                                                  # (L+1, B, 1+m, 1+m)
        # H_s[a, c] = G^{s + pa + pc}[q_a, q_c] for all s < L-1 in one gather (a = 2 q_a + pa).
        hidx = self._h_index.get(m)
        if hidx is None:
            a_ = torch.arange(nb, device=self.device)
            q, pw = a_ // 2, a_ % 2
            sidx = torch.arange(max(L - 1, 0), device=self.device)
            pidx = sidx[:, None, None] + pw[None, :, None] + pw[None, None, :]
            hidx = self._h_index[m] = (pidx, q[None, :, None].expand_as(pidx), q[None, None, :].expand_as(pidx))
        H = Gf[hidx[0], :, hidx[1], hidx[2]].permute(3, 0, 1, 2) if L > 1 else None  # (B, L-1, nb, nb)

        # T = Pi Theta^T as one (B, nb, nb) matrix (rows/cols: u, Au, j_1, Aj_1, ...). Empty
        # slots have c - 1 = 0 and rho = 0, so their rows and columns vanish.
        cm1 = c - 1.0
        T = torch.zeros((B, nb, nb), dtype=self.dtype, device=self.device)
        rm1 = (r[:, 0] - 1.0)
        T[:, 0, 1] = rm1
        T[:, 1, 0] = rm1
        coup = -(r + cm1) * rho                          # (B, m)
        ev = torch.arange(2, nb, 2, device=self.device)
        T[:, 0, ev] = coup
        T[:, ev, 0] = coup
        T[:, ev, ev + 1] = cm1
        T[:, ev + 1, ev] = cm1

        nodes = torch.cat([u[:, None], nU + S], dim=1)  # (B, 1+m)
        PW = []
        for t in range(L):
            Y = self.EE[t][nodes].reshape(B, nb, -1)
            for tp in range(t):
                Y = Y + torch.bmm(H[:, t - 1 - tp], PW[tp])
            PW.append(torch.bmm(T, Y))

        mask_k = self._mask_k.get(m)
        if mask_k is None:
            b_pow = torch.tensor([0, 1] * (1 + m), device=self.device)
            mask_k = self._mask_k[m] = self.pow_mask[b_pow]  # (nb, L, L+1)
        PWs = torch.stack(PW, dim=2)                         # (B, nb, L, d)
        G_ks = torch.einsum("bktd,kts->bksd", PWs, mask_k)   # (B, nb, L+1, d)
        G_qs = G_ks[:, 0::2] + G_ks[:, 1::2]                 # (B, 1+m, L+1, d)

        Vu = torch.cat([G_uu.T[:, None, :], G_ui.permute(1, 2, 0)], dim=1)  # (B, 1+m, L+1)
        du_row = self.alpha * torch.einsum("bqs,bqsd->bd", Vu, G_qs)          # e'_u - e_u
        u_row = self.e_final[u] + du_row
        w = self.alpha * torch.einsum("bqsd,bd->bqs", G_qs, u_row)          # (B, 1+m, L+1)
        if cols is not None:
            # Scores restricted to per-row columns `cols` (B, C). With `base_cols` (float64
            # scores on G) only the change is computed in self.dtype, so rounding error scales
            # with |delta| rather than |score|.
            if base_cols is not None:
                sc = torch.bmm(self.e_items[cols], du_row[:, :, None]).squeeze(2)
            else:
                sc = torch.bmm(self.e_items[cols], u_row[:, :, None]).squeeze(2)
            for s in range(1, L + 1, 2):
                sc = sc + w[:, 0, s : s + 1] * self.PU[s][u[:, None], cols]
            sc = sc + (w[:, 1:, 0][:, :, None] * (S[:, :, None] == cols[:, None, :]).to(sc.dtype)).sum(1)
            for s in range(2, L + 1, 2):
                sc = sc + torch.bmm(w[:, 1:, s].unsqueeze(1), self.PI[s][S[:, :, None], cols[:, None, :]]).squeeze(1)
            if base_cols is not None:
                return base_cols + sc.to(torch.float64)
            return sc
        sc = u_row @ self.e_items.T
        # User seed: odd powers land on items, rows PU[s][u, :].
        for s in range(1, L + 1, 2):
            sc = sc + w[:, 0, s : s + 1] * self.PU[s][u]
        # Item seeds: s = 0 is e_j itself; even s >= 2 are rows PI[s][j, :].
        sc = sc.scatter_add(1, S, w[:, 1:, 0])
        for s in range(2, L + 1, 2):
            sc = sc + torch.bmm(w[:, 1:, s].unsqueeze(1), self.PI[s][S]).squeeze(1)
        return sc
