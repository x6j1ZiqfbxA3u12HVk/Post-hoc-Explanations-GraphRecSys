"""LightGCN inference, graph perturbation and score decomposition (NumPy/SciPy).

Takes trained layer-0 embeddings E0 and a bipartite user-item Graph, propagates over L layers
with symmetric degree normalisation, and scores and ranks items. Removing edges produces a new
Graph, so degrees and D^-1/2 A D^-1/2 are recomputed while E0 stays fixed.
Node order: users 0..|U|-1, then items |U|..|U|+|I|-1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp


class Graph:
    """Bipartite user-item graph defined by 0-based edges (user_id, item_id)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        *,
        _csr_R: sp.csr_matrix | None = None,
    ):
        self.n_users = int(n_users)
        self.n_items = int(n_items)

        if _csr_R is not None:
            self.R = _csr_R
        else:
            if rows is None or cols is None:
                raise ValueError("rows and cols must be provided when _csr_R is not set")
            r_arr = np.asarray(rows, dtype=np.int64)
            c_arr = np.asarray(cols, dtype=np.int64)
            self.R = sp.csr_matrix(
                (np.ones(len(r_arr), dtype=np.float64), (r_arr, c_arr)),
                shape=(self.n_users, self.n_items),
            )
            self.R.sum_duplicates()
            self.R.sort_indices()
            if len(self.R.data) > 0:
                self.R.data[:] = 1.0

        self._deg_u = np.diff(self.R.indptr).astype(np.float64)
        self._deg_i = np.bincount(self.R.indices, minlength=self.n_items).astype(np.float64)
        self._bipartite_norm: sp.csr_matrix | None = None
        self._norm_adj: sp.csr_matrix | None = None
        self._col_data_positions: list[np.ndarray] | None = None

    @property
    def rows(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_users, dtype=np.int64), np.diff(self.R.indptr))

    @property
    def cols(self) -> np.ndarray:
        return self.R.indices.astype(np.int64, copy=False)

    @classmethod
    def from_dataframe(cls, df, n_users: int, n_items: int) -> "Graph":
        return cls(
            n_users,
            n_items,
            df["user_id"].to_numpy(dtype=np.int64),
            df["item_id"].to_numpy(dtype=np.int64),
        )

    @property
    def num_edges(self) -> int:
        return int(self.R.nnz)

    def user_items(self, user: int) -> np.ndarray:
        """N_u: sorted 0-based IDs of historical items user interacted with in this graph."""
        return self.R.indices[self.R.indptr[user] : self.R.indptr[user + 1]].astype(np.int64, copy=True)

    def user_degree(self, user: int) -> int:
        return int(self.R.indptr[user + 1] - self.R.indptr[user])

    def user_degrees(self) -> np.ndarray:
        return self._deg_u.copy()

    def item_degrees(self) -> np.ndarray:
        return self._deg_i.copy()

    def candidate_mask(self, user: int) -> np.ndarray:
        """Boolean mask of I_u = I \\ N_u.

        Compute on the full training graph and keep fixed after removing edges, so that
        deleted history items remain excluded from the candidates.
        """
        mask = np.ones(self.n_items, dtype=bool)
        mask[self.R.indices[self.R.indptr[user] : self.R.indptr[user + 1]]] = False
        return mask

    def without_edges(self, user: int, items: Iterable[int]) -> "Graph":
        """Return a new Graph with the edges {(user, j) : j in items} removed."""
        user = int(user)
        items_arr = np.asarray(list(items), dtype=np.int32)
        if items_arr.size == 0:
            return self

        start, end = int(self.R.indptr[user]), int(self.R.indptr[user + 1])
        row_items = self.R.indices[start:end]
        keep = ~np.isin(row_items, items_arr)
        kept_items = row_items[keep]
        n_removed = len(row_items) - len(kept_items)
        if n_removed == 0:
            return self

        new_indices = np.concatenate([self.R.indices[:start], kept_items, self.R.indices[end:]])
        new_indptr = self.R.indptr.copy()
        new_indptr[user + 1 :] -= n_removed
        new_data = np.ones(len(new_indices), dtype=np.float64)
        new_R = sp.csr_matrix((new_data, new_indices, new_indptr), shape=(self.n_users, self.n_items))
        new_R._has_sorted_indices = True
        new_R._has_canonical_format = True
        return Graph(self.n_users, self.n_items, _csr_R=new_R)

    def bipartite_norm(self) -> sp.csr_matrix:
        """Return R~ = D_U^-1/2 R D_I^-1/2 as a (|U|, |I|) CSR matrix (cached)."""
        if self._bipartite_norm is not None:
            return self._bipartite_norm

        inv_u = np.zeros_like(self._deg_u, dtype=np.float64)
        inv_i = np.zeros_like(self._deg_i, dtype=np.float64)
        u_pos = self._deg_u > 0
        i_pos = self._deg_i > 0
        inv_u[u_pos] = np.power(self._deg_u[u_pos], -0.5)
        inv_i[i_pos] = np.power(self._deg_i[i_pos], -0.5)

        row_of_nnz = np.repeat(np.arange(self.n_users, dtype=np.int64), np.diff(self.R.indptr))
        norm_vals = inv_u[row_of_nnz] * inv_i[self.R.indices]
        self._bipartite_norm = sp.csr_matrix(
            (norm_vals, self.R.indices, self.R.indptr),
            shape=(self.n_users, self.n_items),
            copy=False,
        )
        return self._bipartite_norm

    def _ensure_col_positions(self) -> list[np.ndarray]:
        """CSR data positions of each item column, for degree rescaling in O(|N_j|)."""
        if self._col_data_positions is not None:
            return self._col_data_positions
        nnz = len(self.R.indices)
        order = np.argsort(self.R.indices, kind="stable")
        sorted_cols = self.R.indices[order]
        counts = np.bincount(sorted_cols, minlength=self.n_items)
        splits = np.cumsum(counts)[:-1]
        self._col_data_positions = list(np.split(order.astype(np.int64, copy=False), splits))
        assert sum(len(x) for x in self._col_data_positions) == nnz
        return self._col_data_positions

    def perturbed_bipartite_norm(self, user: int, items: Iterable[int]) -> sp.csr_matrix:
        """R~_{-S} = D_U^-1/2 R_{-S} D_I^-1/2 by rescaling only row u and the columns j in S."""
        user = int(user)
        base_r = self.bipartite_norm()
        req = np.unique(np.asarray(list(items), dtype=np.int64))
        if req.size == 0:
            return base_r

        start, end = int(self.R.indptr[user]), int(self.R.indptr[user + 1])
        if end == start:
            return base_r
        row_items = self.R.indices[start:end]
        pos = np.searchsorted(row_items, req)
        valid = (pos < len(row_items)) & (row_items[np.minimum(pos, len(row_items) - 1)] == req)
        if not np.any(valid):
            return base_r

        removed_items = req[valid]
        removed_pos = pos[valid]
        n_rem = len(removed_items)

        data = base_r.data.copy()
        old_du = self._deg_u[user]
        new_du = old_du - float(n_rem)
        if new_du <= 0.0:
            data[start:end] = 0.0
        else:
            data[start:end] *= np.sqrt(old_du / new_du)
            data[start + removed_pos] = 0.0

        col_positions = self._ensure_col_positions()
        for j in removed_items:
            j_int = int(j)
            old_dj = self._deg_i[j_int]
            new_dj = old_dj - 1.0
            if new_dj > 0.0:
                data[col_positions[j_int]] *= np.sqrt(old_dj / new_dj)

        return sp.csr_matrix((data, base_r.indices, base_r.indptr), shape=base_r.shape, copy=False)

    def norm_adj(self) -> sp.csr_matrix:
        """Full (|U|+|I|, |U|+|I|) symmetric normalised adjacency A~ = D^-1/2 A D^-1/2."""
        if self._norm_adj is not None:
            return self._norm_adj

        r_norm = self.bipartite_norm()
        coo = r_norm.tocoo()
        n_total = self.n_users + self.n_items
        all_rows = np.concatenate([coo.row, self.n_users + coo.col])
        all_cols = np.concatenate([self.n_users + coo.col, coo.row])
        all_vals = np.concatenate([coo.data, coo.data])
        self._norm_adj = sp.csr_matrix((all_vals, (all_rows, all_cols)), shape=(n_total, n_total))
        return self._norm_adj


class LightGCN:
    """LightGCN with frozen E0: propagation, scoring, ranking and the Eq. 3 decomposition."""

    def __init__(self, E0: np.ndarray, n_users: int, n_items: int, n_layers: int = 3):
        if E0.shape[0] != n_users + n_items:
            raise ValueError(
                f"E0 must have {n_users + n_items} rows (users + items), got {E0.shape[0]}"
            )
        self.E0 = np.asarray(E0, dtype=np.float64)
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.L = int(n_layers)
        self.alpha = 1.0 / (self.L + 1)  # uniform layer weights (He et al., 2020)
        # (graph, dtype) -> device tensors. Keyed on the Graph object itself, which the cache
        # holds, rather than id(graph), which may be reused after garbage collection.
        self._gpu_cache: list[tuple[object, object, tuple[object, object, object]]] = []

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        n_users: int,
        n_items: int,
        n_layers: int = 3,
    ) -> "LightGCN":
        """Load layer-0 embeddings from a saved PyTorch checkpoint state dict."""
        import torch

        sd = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        users = sd["embedding_user.weight"].detach().cpu().numpy()
        items = sd["embedding_item.weight"].detach().cpu().numpy()
        return cls(np.vstack([users, items]), n_users, n_items, n_layers)

    def _propagate_r_norm(self, r_norm: sp.csr_matrix) -> tuple[list[np.ndarray], list[np.ndarray]]:
        r_norm_t = r_norm.T  # CSC view, no copy
        u_cur = self.E0[: self.n_users]
        i_cur = self.E0[self.n_users :]
        u_layers = [u_cur]
        i_layers = [i_cur]
        for _ in range(self.L):
            u_cur, i_cur = r_norm @ i_cur, r_norm_t @ u_cur
            u_layers.append(u_cur)
            i_layers.append(i_cur)
        return u_layers, i_layers

    def _bipartite_layers(self, graph: Graph) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Propagate on the user-item block only, avoiding the zero blocks of A."""
        return self._propagate_r_norm(graph.bipartite_norm())

    def scores_without_edges(self, graph: Graph, user: int, items: Iterable[int]) -> np.ndarray:
        """Item scores for `user` on G \\ {(user, j) : j in items} without rebuilding the Graph."""
        r_pert = graph.perturbed_bipartite_norm(user, items)
        u_layers, i_layers = self._propagate_r_norm(r_pert)
        u_final = sum(l[int(user)] for l in u_layers) * self.alpha
        i_final = sum(i_layers) * self.alpha
        return i_final @ u_final

    def _get_gpu_tensors(self, graph: Graph, dtype=None):
        """Return cached device tensors `(base_r, u0, i0)` for `graph`."""
        import torch

        dtype = torch.float64 if dtype is None else dtype
        for g_obj, g_dtype, tensors in self._gpu_cache:
            if g_obj is graph and g_dtype == dtype:
                return tensors
        dev = torch.device("cuda")
        base_r = torch.from_numpy(graph.bipartite_norm().toarray()).to(device=dev, dtype=dtype)
        u0 = torch.from_numpy(self.E0[: self.n_users]).to(device=dev, dtype=dtype)
        i0 = torch.from_numpy(self.E0[self.n_users :]).to(device=dev, dtype=dtype)
        # Keep only the most recent graph to bound device memory.
        self._gpu_cache.clear()
        self._gpu_cache.append((graph, dtype, (base_r, u0, i0)))
        return base_r, u0, i0

    @staticmethod
    def _prepare_chunk_indices(
        chunk_subsets: Sequence[Iterable[int]],
        row_items: np.ndarray,
        old_du: float,
        deg_i_arr: np.ndarray,
    ) -> tuple[np.ndarray, list[int], list[int], list[float]]:
        """Row scale, removed (batch, item) indices and column scales for one chunk of subsets."""
        c_len = len(chunk_subsets)
        row_scales_np = np.ones(c_len, dtype=np.float64)
        b_indices: list[int] = []
        j_indices: list[int] = []
        col_scales: list[float] = []

        if len(row_items) == 0:
            return row_scales_np, b_indices, j_indices, col_scales

        # Fast path when every subset is a single item of `row_items`.
        all_single = True
        single_vals = np.empty(c_len, dtype=np.int64)
        for idx_s, sub in enumerate(chunk_subsets):
            s_list = list(sub)
            if len(s_list) != 1:
                all_single = False
                break
            single_vals[idx_s] = int(s_list[0])

        if all_single:
            pos = np.searchsorted(row_items, single_vals)
            valid = (pos < len(row_items)) & (
                row_items[np.minimum(pos, len(row_items) - 1)] == single_vals
            )
            if np.all(valid):
                new_du = old_du - 1.0
                row_scales_np[:] = float(np.sqrt(old_du / new_du)) if new_du > 0.0 else 0.0
                old_dj = deg_i_arr[single_vals]
                new_dj = old_dj - 1.0
                cs = np.where(new_dj > 0.0, np.sqrt(old_dj / np.maximum(new_dj, 1.0)), 0.0)
                return (
                    row_scales_np,
                    list(range(c_len)),
                    single_vals.tolist(),
                    cs.astype(np.float64).tolist(),
                )

        for local_b, sub in enumerate(chunk_subsets):
            req = np.unique(np.asarray(list(sub), dtype=np.int64))
            if req.size == 0:
                continue
            pos = np.searchsorted(row_items, req)
            valid = (pos < len(row_items)) & (
                row_items[np.minimum(pos, len(row_items) - 1)] == req
            )
            if not np.any(valid):
                continue

            rem = req[valid]
            new_du = old_du - float(len(rem))
            row_scales_np[local_b] = float(np.sqrt(old_du / new_du)) if new_du > 0.0 else 0.0

            for j_val in rem:
                j_int = int(j_val)
                old_dj = float(deg_i_arr[j_int])
                new_dj = old_dj - 1.0
                b_indices.append(local_b)
                j_indices.append(j_int)
                col_scales.append(float(np.sqrt(old_dj / new_dj)) if new_dj > 0.0 else 0.0)

        return row_scales_np, b_indices, j_indices, col_scales

    def scores_without_edges_batch(
        self,
        graph: Graph,
        user: int,
        subsets: Sequence[Iterable[int]],
        chunk_size: int = 256,
        use_gpu: bool = True,
        gpu_dtype: str = "float64",
    ) -> np.ndarray:
        """Item scores for `user` after removing each subset in `subsets`.

        On a GPU, chunk index tables are prepared on worker threads while earlier chunks are
        propagated with batched dense products. `gpu_dtype="float64"` matches the CPU result up
        to summation order; `"float32"` is faster but has score errors around 5e-6, enough to
        reorder near-tied candidates. `models.lowrank_perturbation.UserDeltaEngine` is exact
        and usually faster for explanation search.
        """
        n_sub = len(subsets)
        if n_sub == 0:
            return np.empty((0, self.n_items), dtype=np.float64)

        can_gpu = False
        if use_gpu and (graph.n_users * graph.n_items) <= 4_000_000:
            try:
                import torch

                can_gpu = torch.cuda.is_available()
            except ImportError:
                can_gpu = False

        if not can_gpu:
            out = np.empty((n_sub, self.n_items), dtype=np.float64)
            for idx, sub in enumerate(subsets):
                out[idx] = self.scores_without_edges(graph, user, sub)
            return out

        from concurrent.futures import ThreadPoolExecutor
        import torch

        user = int(user)
        base_r_gpu, u0_gpu, i0_gpu = self._get_gpu_tensors(
            graph, dtype=torch.float64 if gpu_dtype == "float64" else torch.float32
        )
        if gpu_dtype == "float64":
            chunk_size = min(chunk_size, 64)  # float64 blocks take twice the memory
        dev = base_r_gpu.device
        dtype = base_r_gpu.dtype

        start, end = int(graph.R.indptr[user]), int(graph.R.indptr[user + 1])
        row_items = graph.R.indices[start:end]
        old_du = float(graph._deg_u[user])
        deg_i_arr = graph._deg_i

        chunks = [
            (c_start, min(c_start + chunk_size, n_sub))
            for c_start in range(0, n_sub, chunk_size)
        ]
        out = np.empty((n_sub, self.n_items), dtype=np.float64)

        with ThreadPoolExecutor(max_workers=min(len(chunks), 4)) as pool, torch.no_grad():
            # Prepare all chunks up front so later chunks are ready while earlier ones run.
            futures = [
                (
                    c_start,
                    c_end,
                    pool.submit(
                        self._prepare_chunk_indices,
                        subsets[c_start:c_end],
                        row_items,
                        old_du,
                        deg_i_arr,
                    ),
                )
                for c_start, c_end in chunks
            ]

            gpu_chunks: list[tuple[int, int, torch.Tensor]] = []
            for c_start, c_end, fut in futures:
                c_len = c_end - c_start
                row_scales_np, b_indices, j_indices, col_scales = fut.result()

                r_batch = base_r_gpu.unsqueeze(0).expand(c_len, -1, -1).clone()
                row_scales_t = torch.from_numpy(row_scales_np).to(
                    device=dev, dtype=dtype, non_blocking=True
                ).unsqueeze(1)
                r_batch[:, user, :] *= row_scales_t

                if b_indices:
                    b_t = torch.tensor(b_indices, device=dev, dtype=torch.long)
                    j_t = torch.tensor(j_indices, device=dev, dtype=torch.long)
                    cs_t = torch.tensor(col_scales, device=dev, dtype=dtype).unsqueeze(1)
                    r_batch[b_t, user, j_t] = 0.0
                    r_batch[b_t, :, j_t] *= cs_t

                u_cur = u0_gpu.unsqueeze(0).expand(c_len, -1, -1)
                i_cur = i0_gpu.unsqueeze(0).expand(c_len, -1, -1)
                u_acc = u_cur.clone()
                i_acc = i_cur.clone()
                r_batch_t = r_batch.transpose(1, 2)

                for _ in range(self.L):
                    u_cur, i_cur = torch.bmm(r_batch, i_cur), torch.bmm(r_batch_t, u_cur)
                    u_acc = u_acc + u_cur
                    i_acc = i_acc + i_cur

                u_final = (u_acc[:, user, :] * self.alpha).unsqueeze(2)
                i_final = i_acc * self.alpha
                scores_chunk = torch.bmm(i_final, u_final).squeeze(2)
                gpu_chunks.append((c_start, c_end, scores_chunk))

            # Copy results back once all chunks have been queued.
            for c_start, c_end, scores_chunk in gpu_chunks:
                out[c_start:c_end] = scores_chunk.cpu().numpy().astype(np.float64)

        return out

    def layer_embeddings(self, graph: Graph) -> list[np.ndarray]:
        """Return [E^(0), E^(1), ..., E^(L)] propagated over `graph` without retraining."""
        u_layers, i_layers = self._bipartite_layers(graph)
        return [np.vstack([u_l, i_l]) for u_l, i_l in zip(u_layers, i_layers)]

    def final_embeddings(self, graph: Graph) -> tuple[np.ndarray, np.ndarray]:
        """Return final (user_embeddings, item_embeddings) averaged over layers 0..L."""
        u_layers, i_layers = self._bipartite_layers(graph)
        return sum(u_layers) * self.alpha, sum(i_layers) * self.alpha

    def scores(self, graph: Graph, user: int) -> np.ndarray:
        """Predicted relevance score y_hat_{ui} = e_u^T e_i for all items i."""
        users_emb, items_emb = self.final_embeddings(graph)
        return items_emb @ users_emb[user]

    def all_scores(self, graph: Graph) -> np.ndarray:
        """Full (n_users, n_items) score matrix U @ I^T."""
        users_emb, items_emb = self.final_embeddings(graph)
        return users_emb @ items_emb.T

    @staticmethod
    def rank(scores: np.ndarray, item: int, candidate_mask: np.ndarray) -> int:
        """1-based candidate rank, consistent with `top_k` (ties broken by ascending ID)."""
        item = int(item)
        cand_ids = np.flatnonzero(candidate_mask)
        cand_scores = scores[cand_ids]
        target_score = scores[item]
        higher = np.sum(cand_scores > target_score)
        tied_smaller_id = np.sum((cand_scores == target_score) & (cand_ids < item))
        return int(1 + higher + tied_smaller_id)

    @staticmethod
    def ranks_for_items(
        scores: np.ndarray,
        items: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> np.ndarray:
        """Vectorised candidate ranks consistent with `top_k` over fixed `candidate_mask`."""
        items_arr = np.asarray(items, dtype=np.int64)
        cand_ids = np.flatnonzero(candidate_mask)
        cand_scores = scores[cand_ids][:, None]
        target_scores = scores[items_arr][None, :]
        higher = np.sum(cand_scores > target_scores, axis=0)
        tied_smaller = np.sum(
            (cand_scores == target_scores) & (cand_ids[:, None] < items_arr[None, :]),
            axis=0,
        )
        return 1 + higher + tied_smaller

    @staticmethod
    def top_k(scores: np.ndarray, k: int, candidate_mask: np.ndarray) -> np.ndarray:
        """Top-K candidate item IDs ordered by descending score (ties broken by ascending ID)."""
        idx = np.flatnonzero(candidate_mask)
        return idx[np.argsort(-scores[idx], kind="stable")[:k]]

    def score_terms(
        self,
        graph: Graph,
        user: int,
        item: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Decompose y_hat_{ui} = own_term + sum_{j in N_u} c_{ui}(j) (Eq. 3)."""
        _, i_layers = self._bipartite_layers(graph)
        e_i = (sum(i_layers) * self.alpha)[item]
        own = float(self.alpha * (self.E0[user] @ e_i))

        past = graph.user_items(user)
        if len(past) == 0:
            return own, past, np.empty(0, dtype=np.float64)

        deg_u = float(len(past))
        deg_j = graph._deg_i[past]
        agg = sum(i_layers[l - 1][past] for l in range(1, self.L + 1)) * self.alpha
        terms = (agg @ e_i) / np.sqrt(deg_u * deg_j)
        return own, past, terms
