"""Exact low-rank edge-deletion scoring for LightGCN.

Deleting the edges {(u, j) : j in S} from G changes the symmetric normalised adjacency
A~ = D^-1/2 A D^-1/2 only in (a) user u's row/column (removed entries + re-normalisation by
the new degree |N_u| - |S|) and (b) the columns of the removed items j in S (re-normalisation
by deg(j) - 1).  In the user-item block R~ this difference is exactly

    R~_{-S} - R~ = e_u a^T + sum_{j in S} b_j e_j^T,
    a   = (r - 1) A e_u - r * sum_{j in S} A[u, j] e_j,            r   = sqrt(d_u / (d_u - |S|))
    b_j = (c_j - 1) (A e_j - A[u, j] e_u),                          c_j = sqrt(d_j / (d_j - 1))

(with r = 0 if every edge of u is removed and c_j = 0 if u was j's only neighbour), so the
node-level difference Delta = P Q^T has rank <= 2(|S| + 1) and both P and Q lie in the span of
the 2(|S| + 1) Krylov seed vectors B = [e_u, A e_u, e_j, A e_j (j in S)].

Writing E'^l = E^l + F^l for the perturbed layer-l embeddings (frozen E^0), the recursion
F^{l+1} = A F^l + Delta E'^l with F^0 = 0 unrolls to F^l = sum_{t<l} A^{l-1-t} P W^t, where the
(rank x d) matrices W^t = Q^T E'^t obey a tiny closed-form recursion

    W^t = Theta^T [ B^T E^t + sum_{t'<t} (B^T A^{t-1-t'} B) Pi W^{t'} ]      (P = B Pi, Q = B Theta)

involving only Gram entries (A^p)[x, y] for x, y in {u} U S, p <= L.  The perturbed final
embeddings are e'_final = e_final + alpha * sum_{t=0}^{L-1} (sum_{s=0}^{L-1-t} A^s) P W^t.

Everything depends only on the Krylov columns V[x, s] = A^s e_x (x in {u} U basis, s = 0..L),
computed once per user by L propagations of an indicator block in float64. Each subset S is
then scored with O(|I| (d + L |S|)) work and no further propagation; the result equals
`LightGCN.scores(graph.without_edges(u, S), u)` up to float64 summation order.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp


def _gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:  # pragma: no cover
        return False


class GraphLayerCache:
    """Per-graph float64 layer embeddings E^0..E^L and the normalised bipartite block R~."""

    def __init__(self, model, graph, use_gpu: bool = True):
        self.graph = graph
        self.n_users = graph.n_users
        self.n_items = graph.n_items
        self.r_norm = graph.bipartite_norm().tocsr()
        self.r_norm_t = self.r_norm.T.tocsr()
        layers = model.layer_embeddings(graph)  # E^0..E^L, each (n_nodes, d)
        self.layers = np.stack(layers, axis=0)  # (L+1, n_nodes, d)
        self.final = self.layers.sum(axis=0) * model.alpha
        self.use_gpu = bool(use_gpu) and _gpu_available() and (
            graph.n_users * graph.n_items <= 25_000_000
        )
        self._r_gpu = None

    def _gpu_r(self):
        import torch

        if self._r_gpu is None:
            self._r_gpu = torch.from_numpy(self.r_norm.toarray()).to("cuda", torch.float64)
        return self._r_gpu

    def item_seed_powers(self, n_seeds: int, item_ids: np.ndarray, L: int):
        """For item seeds e_j: return per power s = 0..L the (side, block) pair of A^s e_j."""
        X = np.zeros((self.n_items, n_seeds), dtype=np.float64)
        X[item_ids, np.arange(n_seeds)] = 1.0
        return self._alternate(X, start_side="item", L=L)

    def user_seed_powers(self, user: int, L: int):
        X = np.zeros((self.n_users, 1), dtype=np.float64)
        X[int(user), 0] = 1.0
        return self._alternate(X, start_side="user", L=L)

    def _alternate(self, X: np.ndarray, start_side: str, L: int):
        """A^s X for s = 0..L in float64, alternating between R~ and R~^T by bipartite parity."""
        out = [(start_side, X)]
        side = start_side
        if self.use_gpu and X.shape[1] >= 8:
            import torch

            r = self._gpu_r()
            cur = torch.from_numpy(X).to("cuda", torch.float64)
            gpu_out = []
            for _ in range(L):
                if side == "item":
                    cur, side = r @ cur, "user"
                else:
                    cur, side = r.T @ cur, "item"
                gpu_out.append((side, cur))
            out.extend((s, t.cpu().numpy()) for s, t in gpu_out)
            return out
        cur = X
        for _ in range(L):
            if side == "item":
                cur, side = self.r_norm @ cur, "user"
            else:
                cur, side = self.r_norm_t @ cur, "item"
            out.append((side, np.asarray(cur)))
        return out


class UserDeltaEngine:
    """Low-rank deletion scorer for one user u on graph G (see module docstring).

    Basis items (the j whose deletion may be requested) are added lazily; any subset of N_u can
    be scored, and the Krylov columns are computed only for items actually requested.
    """

    max_chunk_elems = 3_000_000  # bound on per-chunk gathered work arrays

    def __init__(self, model, graph, user: int, layer_cache: GraphLayerCache | None = None,
                 basis_items: Sequence[int] | None = None):
        self.model = model
        self.graph = graph
        self.user = int(user)
        self.n_users = graph.n_users
        self.n_items = graph.n_items
        self.L = int(model.L)
        self.alpha = float(model.alpha)
        self.lc = layer_cache if layer_cache is not None else GraphLayerCache(model, graph)
        if self.lc.graph is not graph:
            raise ValueError("layer_cache was built for a different Graph object")

        self.history = graph.user_items(self.user)
        self._hist_set = set(self.history.tolist())
        self.deg_u = float(len(self.history))
        self.deg_i = graph._deg_i

        self.e_u = self.lc.final[self.user].copy()
        self.e_items = self.lc.final[self.n_users :]
        self.base_scores = self.e_items @ self.e_u

        # Slot 0 = user u. For each slot x we store, on the output rows [u] + items:
        #   Vr[x, s, :]  = (A^s e_x)[rows]   s = 0..L
        self._slot: dict[int, int] = {}
        self._row_of_slot: list[int] = [0]  # row index in `rows` space: user -> 0, item j -> 1+j
        self._Vr = self._user_block()
        self._rebuild_derived()
        self.n_precomputed = 0
        if basis_items is not None:
            self.ensure_basis(basis_items)

    def _rows_from_powers(self, powers, n_cols: int) -> np.ndarray:
        """Stack A^s X restricted to rows [u] + items -> (n_cols, L+1, 1+|I|)."""
        Vr = np.zeros((n_cols, self.L + 1, 1 + self.n_items), dtype=np.float64)
        for s, (side, block) in enumerate(powers):
            if side == "user":
                Vr[:, s, 0] = block[self.user]
            else:
                Vr[:, s, 1:] = block.T
        return Vr

    def _user_block(self) -> np.ndarray:
        return self._rows_from_powers(self.lc.user_seed_powers(self.user, self.L), 1)

    def ensure_basis(self, items: Iterable[int]) -> None:
        new_items = sorted({int(j) for j in np.asarray(list(items), dtype=np.int64).ravel()} - set(self._slot))
        if not new_items:
            return
        ids = np.asarray(new_items, dtype=np.int64)
        V_new = self._rows_from_powers(self.lc.item_seed_powers(len(ids), ids, self.L), len(ids))
        base = self._Vr.shape[0]
        self._Vr = np.concatenate([self._Vr, V_new], axis=0)
        for k, j in enumerate(new_items):
            self._slot[j] = base + k
            self._row_of_slot.append(1 + j)
        self.n_precomputed += len(new_items)
        self._rebuild_derived()

    def _rebuild_derived(self) -> None:
        L = self.L
        Vr = self._Vr
        row_of_slot = np.asarray(self._row_of_slot, dtype=np.int64)
        # (A^s e_x)[u] for every slot x and power s (user-row values)
        self._V_user = np.ascontiguousarray(Vr[:, :, 0])  # (nslots, L+1)
        # Dense item-row values (A^s e_x)[items], flattened to rows (slot * (L+1) + s). By
        # bipartite parity only half of these rows are non-zero; they are never referenced.
        self._V_items = np.ascontiguousarray(Vr[:, :, 1:]).reshape(-1, self.n_items)
        # gram[y, p, x] = (A^p e_y)[x] for basis nodes x, y
        self._gram = Vr[:, :, row_of_slot]
        node_ids = np.where(row_of_slot == 0, self.user, self.n_users + row_of_slot - 1)
        self._Erows = self.lc.layers[:, node_ids, :]  # (L+1, nslots, d)
        self._slot_lookup = np.full(self.n_items, -1, dtype=np.int64)
        for j, sl in self._slot.items():
            self._slot_lookup[j] = sl
        # mask[pow, t, s] = 1  iff  (sum_{s'=0}^{L-1-t} A^{s'+pow}) contains A^s
        mask = np.zeros((2, L, L + 1))
        for pw in range(2):
            for t in range(L):
                for sp in range(L - t):
                    if sp + pw <= L:
                        mask[pw, t, sp + pw] = 1.0
        self._pow_mask = mask

    def scores_batch(self, subsets: Sequence[Iterable[int]]) -> np.ndarray:
        """Scores of all items for user u on G_{-S}, for every S in `subsets`.

        Items of S that are not in N_u are ignored (consistent with `Graph.without_edges`).
        """
        n_sub = len(subsets)
        out = np.empty((n_sub, self.n_items), dtype=np.float64)
        if n_sub == 0:
            return out
        hist_set = self._hist_set
        groups: dict[int, list[tuple[int, list[int]]]] = {}
        for idx, sub in enumerate(subsets):
            req = sorted({int(x) for x in sub} & hist_set)
            groups.setdefault(len(req), []).append((idx, req))
        for m, members in groups.items():
            idx_arr = np.asarray([i for i, _ in members], dtype=np.int64)
            if m == 0:
                out[idx_arr] = self.base_scores
                continue
            S = np.asarray([s for _, s in members], dtype=np.int64).reshape(len(members), m)
            self.ensure_basis(np.unique(S))
            chunk = max(16, int(self.max_chunk_elems // ((2 + 2 * m) ** 2 * max(self.L, 1) * 8)))
            for c0 in range(0, len(idx_arr), chunk):
                out[idx_arr[c0 : c0 + chunk]] = self._scores_fixed_size(S[c0 : c0 + chunk])
        return out

    def _scores_fixed_size(self, S: np.ndarray) -> np.ndarray:
        Bsz, m = S.shape
        L = self.L
        # Basis B = [e_u, A e_u, (e_j, A e_j) for j in S], 2 + 2m vectors.
        slots = self._slot_lookup[S]  # (Bsz, m)
        node_slots = np.concatenate([np.zeros((Bsz, 1), dtype=np.int64), slots], axis=1)

        # Degree renormalisation coefficients.
        new_du = self.deg_u - m
        r = float(np.sqrt(self.deg_u / new_du)) if new_du > 0 else 0.0
        dj = self.deg_i[S]  # (Bsz, m)
        c = np.where(dj > 1.0, np.sqrt(dj / np.maximum(dj - 1.0, 1.0)), 0.0)
        rho = 1.0 / np.sqrt(self.deg_u * dj)  # A[u, j]

        # Delta = P Q^T is a sum of 2(1+m) rank-1 terms, with P = B Pi and Q = B Theta:
        #   term 0     : p = e_u,   q = a     a   = (r-1) A e_u - r sum_k rho_k e_jk
        #   term 1     : p = a,     q = e_u
        #   term 2+2k  : p = b_k,   q = e_jk  b_k = (c_k-1)(A e_jk - rho_k e_u)
        #   term 3+2k  : p = e_jk,  q = b_k
        # Pi and Theta are fixed-pattern sparse, so Theta^T Y and Pi W are applied as O(nb d)
        # broadcast operations; only the Gram products H_s (PW) remain dense batched matmuls.
        cm1 = (c - 1.0)[:, :, None]   # (Bsz, m, 1)
        rho3 = rho[:, :, None]        # (Bsz, m, 1)

        def theta_t(Y: np.ndarray) -> np.ndarray:  # W = Theta^T Y  (rank-term coefficients)
            Wt = np.empty_like(Y)
            Wt[:, 0] = (r - 1.0) * Y[:, 1] - r * np.einsum("bk,bkd->bd", rho, Y[:, 2::2])
            Wt[:, 1] = Y[:, 0]
            Wt[:, 2::2] = Y[:, 2::2]
            Wt[:, 3::2] = cm1 * (Y[:, 3::2] - rho3 * Y[:, 0:1])
            return Wt

        def pi_mul(Wt: np.ndarray) -> np.ndarray:  # PW = Pi W  (coefficients on basis B)
            PWt = np.empty_like(Wt)
            PWt[:, 0] = Wt[:, 0] - np.einsum("bk,bkd->bd", (c - 1.0) * rho, Wt[:, 2::2])
            PWt[:, 1] = (r - 1.0) * Wt[:, 1]
            PWt[:, 2::2] = Wt[:, 3::2] - r * rho3 * Wt[:, 1:2]
            PWt[:, 3::2] = cm1 * Wt[:, 2::2]
            return PWt

        b_node = np.repeat(node_slots, 2, axis=1)  # (Bsz, nb) slot of basis element
        b_pow = np.tile(np.array([0, 1], dtype=np.int64), 1 + m)  # (nb,) 0 -> e_x, 1 -> A e_x

        # Gram H_s = B^T A^s B: (B_a)^T A^s B_b = (A^{s+pa+pb})[x_a, x_b] = gram[x_b, s+pa+pb, x_a]
        H = []
        for s in range(max(L - 1, 0)):
            P_tot = s + b_pow[:, None] + b_pow[None, :]
            H.append(self._gram[b_node[:, None, :], P_tot[None, :, :], b_node[:, :, None]])

        PW = []
        for t in range(L):
            # B^T E^t: e_x^T E^t = E^t[x], (A e_x)^T E^t = E^{t+1}[x]
            Y = self._Erows[t + b_pow[None, :], b_node, :]  # (Bsz, nb, d)
            for tp in range(t):
                Y = Y + H[t - 1 - tp] @ PW[tp]
            PW.append(pi_mul(theta_t(Y)))  # (Bsz, nb, d)

        # Coefficients of the final-embedding increment on the Krylov columns A^s e_x:
        #   e'_final - e_final = alpha * sum_t sum_k (M_{L-1-t} A^{pow_k} e_{x_k}) PW^t[k]
        #                      = alpha * sum_k sum_s mask[pow_k, t, s] (A^s e_{x_k}) PW^t[k]
        mask_k = self._pow_mask[b_pow]  # (nb, L, L+1)
        PWs = np.stack(PW, axis=2)  # (Bsz, nb, L, d)
        G_ks = np.einsum("bktd,kts->bksd", PWs, mask_k)  # (Bsz, nb, L+1, d)
        # merge the two basis elements (pow 0 / 1) of each node slot -> (Bsz, 1+m, L+1, d)
        G_qs = G_ks[:, 0::2] + G_ks[:, 1::2]

        # user row: e'_u = e_u + alpha * sum_{q,s} (A^s e_{x_q})[u] G_qs
        Vu = self._V_user[node_slots]  # (Bsz, 1+m, L+1)
        u_row = self.e_u[None, :] + self.alpha * np.einsum("bqs,bqsd->bd", Vu, G_qs)

        # item rows: scores = e_I e'_u + alpha * sum_{q,s} (A^s e_{x_q})[I] (G_qs e'_u)
        w = self.alpha * np.einsum("bqsd,bd->bqs", G_qs, u_row)  # (Bsz, 1+m, L+1)
        scores = u_row @ self.e_items.T
        # s = 0 for item seeds: A^0 e_j = e_j contributes only to item j itself
        b_idx = np.repeat(np.arange(Bsz), m)
        np.add.at(scores, (b_idx, S.ravel()), w[:, 1:, 0].ravel())
        # remaining non-zero item-side powers by bipartite parity:
        #   user seed (q = 0): odd s;  item seeds (q >= 1): even s >= 2
        s_user = np.arange(1, L + 1, 2)
        s_item = np.arange(2, L + 1, 2)
        Lp1 = L + 1
        rows_u = (node_slots[:, 0:1] * Lp1 + s_user[None, :])  # (Bsz, n_su)
        vals_u = w[:, 0, s_user]
        rows_i = (node_slots[:, 1:, None] * Lp1 + s_item[None, None, :]).reshape(Bsz, -1)
        vals_i = w[:, 1:, :][:, :, s_item].reshape(Bsz, -1)
        cols = np.concatenate([rows_u, rows_i], axis=1)
        vals = np.concatenate([vals_u, vals_i], axis=1)
        if cols.shape[1]:
            Cmat = sp.csr_matrix(
                (vals.ravel(), cols.ravel(), np.arange(0, Bsz * cols.shape[1] + 1, cols.shape[1])),
                shape=(Bsz, self._V_items.shape[0]),
            )
            scores += np.asarray(Cmat @ self._V_items)
        return scores
