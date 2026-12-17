"""Batched GPU implementation of the Beam+Swap counterfactual search.

Runs the stages of `explain_counterfactual_search` (screen, beam, prune, fill, 1-swap) for many
(user, target) pairs at once as padded tensor operations. Candidate deletion sets are scored by
`models.gpu_delta_engine.GPUDeltaEngine`. Only the frozen model, the training graph and each
user's history N_u are used.

Runtimes are reported as throughput (total wall time / number of explanations), the same
convention used for the batched CoSRec and GNNExplainer baselines.

Differences from the sequential implementation: candidate sets with bit-identical keys may be
tie-broken differently, and duplicate beam states are detected with order-independent 64-bit
set hashes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from models.gpu_delta_engine import GPUDeltaEngine

EXIT_KEY = 1e7  # composite keys >= EXIT_KEY mean the target left the Top-K


@dataclass
class SearchConfig:
    pool_size: int = 18
    eq3_extra: int = 8
    beam_width: int = 3
    beam_depth: int = 5
    swap_rounds: int = 3
    fill: str = "greedy"
    competitors: int | None = 200


FULL_CONFIG = SearchConfig(competitors=50)


@dataclass
class SearchResult:
    orders: list[np.ndarray]
    one_shot_orders: list[np.ndarray]
    seconds: dict[str, float] = field(default_factory=dict)
    n_evaluated_sets: int = 0
    stage_evals: dict[str, int] = field(default_factory=dict)


class VectorizedCounterfactualSearch:
    def __init__(self, engine: GPUDeltaEngine, graph, score_cache, seed: int = 2020):
        self.eng = engine
        self.graph = graph
        self.sc = score_cache
        self.dev = engine.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.codes = torch.randint(1, 2**62, (graph.n_items,), generator=g, dtype=torch.long).to(self.dev)
        self.n_eval = 0
        final = sum(score_cache.layers) * score_cache.model.alpha  # float64 embeddings on G
        self.users_final = final[: graph.n_users]
        self.items_final = final[graph.n_users :]
        self.u_t = self.t_t = self.cols_t = self.base_t = None

    def warmup(self, n_pairs: int = 256, top_k: int = 20, max_steps: int = 10, cfg: "SearchConfig | None" = None,
               seed: int = 0) -> float:
        """Run the search once on random (user, candidate) pairs so that all kernels are loaded.

        Returns the elapsed seconds, which are reported separately from per-explanation time.
        """
        t0 = time.perf_counter()
        self.eng.warmup()
        rng = np.random.default_rng(seed)
        pairs = []
        for u in rng.choice(self.graph.n_users, size=n_pairs, replace=True):
            cand = np.flatnonzero(self.graph.candidate_mask(int(u)))
            pairs.append((int(u), int(rng.choice(cand))))
        self.run(pairs, top_k=top_k, max_steps=max_steps, cfg=cfg)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _keys(self, pidx, S, k):
        """Search keys of deletion sets S (n, m) for the recommendations with pair indices `pidx`."""
        self.n_eval += int(S.shape[0])
        cols = None if self.cols_t is None else self.cols_t[pidx]
        base = None if self.base_t is None else self.base_t[pidx]
        return self.eng.keys_padded(self.u_t[pidx], S, self.t_t[pidx], k, cols=cols, base_cols=base)

    def _stage1(self, users: np.ndarray, targets: np.ndarray, k: int):
        """Key, rank and target score on G_{-j} for every j in N_u."""
        uniq = np.unique(users)
        hist = {int(u): self.graph.user_items(int(u)) for u in uniq}
        P = len(users)
        Hmax = max(len(hist[int(u)]) for u in users)
        lens = np.asarray([len(hist[int(u)]) for u in users])
        comb_pair = np.repeat(np.arange(P), lens)
        comb_pos = np.concatenate([np.arange(n) for n in lens])
        comb_item = np.concatenate([hist[int(u)] for u in users])
        pidx = torch.from_numpy(comb_pair).to(self.dev)
        S = torch.from_numpy(comb_item).to(self.dev)[:, None]
        kv, rv, _, sv = self._keys(pidx, S, k)
        keys = np.full((P, Hmax), -np.inf)
        ranks = np.zeros((P, Hmax), dtype=np.int64)
        keys[comb_pair, comb_pos] = kv.cpu().numpy()
        ranks[comb_pair, comb_pos] = rv.cpu().numpy()
        tsc = np.zeros((P, Hmax))
        tsc[comb_pair, comb_pos] = sv.cpu().numpy()
        return hist, keys, ranks, tsc

    def run(
        self,
        pairs: Sequence[tuple[int, int]],
        top_k: int = 20,
        max_steps: int | Sequence[int] = 10,
        cfg: SearchConfig | None = None,
        base_ranks: dict[tuple[int, int], int] | None = None,
        chunk_pairs: int = 256,
    ) -> SearchResult:
        P_all = len(pairs)
        if P_all > chunk_pairs:
            t_outer = time.perf_counter()
            steps_full = (
                np.full(P_all, int(max_steps), dtype=np.int64)
                if np.isscalar(max_steps)
                else np.asarray(max_steps, dtype=np.int64)
            )
            # Sort by effective step budget so each chunk pads to a similar depth.
            eff_steps = np.minimum(
                steps_full, np.asarray([self.graph.user_degree(int(u)) for u, _ in pairs], dtype=np.int64)
            )
            perm = np.argsort(eff_steps, kind="stable")
            orders_out: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * P_all
            oneshot_out: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * P_all
            agg_secs: dict[str, float] = {}
            agg_ev: dict[str, int] = {}
            tot_evals = 0
            for c0 in range(0, P_all, chunk_pairs):
                idx_slice = perm[c0 : min(c0 + chunk_pairs, P_all)]
                sub_pairs = [pairs[int(i)] for i in idx_slice]
                sub_steps = steps_full[idx_slice]
                sub_res = self._run_single_batch(sub_pairs, top_k=top_k, max_steps=sub_steps, cfg=cfg)
                for loc_i, orig_i in enumerate(idx_slice):
                    orders_out[int(orig_i)] = sub_res.orders[loc_i]
                    oneshot_out[int(orig_i)] = sub_res.one_shot_orders[loc_i]
                for sk, sv in sub_res.seconds.items():
                    if sk != "total":
                        agg_secs[sk] = agg_secs.get(sk, 0.0) + sv
                for ek, ev_cnt in sub_res.stage_evals.items():
                    agg_ev[ek] = agg_ev.get(ek, 0) + ev_cnt
                tot_evals += sub_res.n_evaluated_sets
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            agg_secs["total"] = time.perf_counter() - t_outer
            return SearchResult(
                orders=orders_out,
                one_shot_orders=oneshot_out,
                seconds=agg_secs,
                n_evaluated_sets=tot_evals,
                stage_evals=agg_ev,
            )
        return self._run_single_batch(pairs, top_k=top_k, max_steps=max_steps, cfg=cfg)

    def _run_single_batch(
        self,
        pairs: Sequence[tuple[int, int]],
        top_k: int = 20,
        max_steps: int | Sequence[int] = 10,
        cfg: SearchConfig | None = None,
    ) -> SearchResult:
        cfg = cfg or SearchConfig()
        k = int(top_k)
        t0 = time.perf_counter()
        secs: dict[str, float] = {}
        ev: dict[str, int] = {}
        self.n_eval = 0
        users = np.asarray([int(u) for u, _ in pairs], dtype=np.int64)
        targets = np.asarray([int(t) for _, t in pairs], dtype=np.int64)
        P = len(pairs)
        steps_arr = np.full(P, int(max_steps)) if np.isscalar(max_steps) else np.asarray(max_steps, dtype=np.int64)

        # Per-pair competitor columns: the target first, then the top-C other candidates.
        self.u_t = torch.from_numpy(users).to(self.dev)
        self.t_t = torch.from_numpy(targets).to(self.dev)
        self.cols_t = None
        self.base_t = None
        if cfg.competitors is not None:
            # At least 3K competitors so the K-th competitor and likely risers are scored.
            Cc = max(int(cfg.competitors), 3 * k)
            cols = np.empty((P, Cc + 1), dtype=np.int64)
            for p in range(P):
                sc = self.items_final @ self.users_final[users[p]]
                cand = self.graph.candidate_mask(int(users[p]))
                cand[targets[p]] = False
                ids = np.flatnonzero(cand)
                if len(ids) > Cc:
                    top = ids[np.argpartition(-sc[ids], Cc - 1)[:Cc]]
                else:  # pad by repeating the strongest competitor
                    top = ids[np.argsort(-sc[ids])]
                    top = np.concatenate([top, np.full(Cc - len(top), top[0])])
                cols[p, 0] = targets[p]
                cols[p, 1:] = top
            self.cols_t = torch.from_numpy(cols).to(self.dev)
            if self.eng.dtype != torch.float64:  # keep base scores in float64
                base = np.stack([self.items_final[cols[p]] @ self.users_final[users[p]] for p in range(P)])
                self.base_t = torch.from_numpy(base).to(self.dev)
        hist, keys1, ranks1, tsc1 = self._stage1(users, targets, k)
        secs["stage1"] = time.perf_counter() - t0
        ev["stage1"] = self.n_eval - sum(ev.values())

        one_shot: list[np.ndarray] = []
        stage1: list[np.ndarray] = []
        pools: list[list[int]] = []
        pool_keys: list[list[float]] = []
        for p in range(P):
            h = hist[int(users[p])]
            n = len(h)
            kk = keys1[p, :n]
            # Leave-One-Out order: rank drop desc, new target score asc, item id asc.
            one_shot.append(h[np.lexsort((h, tsc1[p, :n], -ranks1[p, :n]))])
            order = np.lexsort((h, -kk))
            s1 = h[order]
            stage1.append(s1)
            steps_arr[p] = min(steps_arr[p], n)
            cap = min(max(cfg.pool_size, int(steps_arr[p]) + 4), n)
            pool = s1[:cap].tolist()
            pk = kk[order][:cap].tolist()
            hist_terms_h, terms = self.sc.contributions(int(users[p]), int(targets[p]))
            eq3 = hist_terms_h[np.lexsort((hist_terms_h, -terms))]
            pos_of = {int(j): i for i, j in enumerate(h)}
            seen = set(pool)
            for j in eq3[: cfg.eq3_extra]:
                j = int(j)
                if j not in seen:
                    pool.append(j)
                    pk.append(float(kk[pos_of[j]]))
                    seen.add(j)
            pools.append(pool)
            pool_keys.append(pk)
        secs["screen"] = time.perf_counter() - t0 - secs["stage1"]
        ev["screen"] = self.n_eval - sum(ev.values())

        C = max(len(p) for p in pools)
        Dmax = int(steps_arr.max())
        pool_np = np.full((P, C), -1, dtype=np.int64)
        pk_np = np.full((P, C), -np.inf)
        for p in range(P):
            pool_np[p, : len(pools[p])] = pools[p]
            pk_np[p, : len(pools[p])] = pool_keys[p]
        pool_t = torch.from_numpy(pool_np).to(self.dev)
        pk_t = torch.from_numpy(pk_np).to(self.dev)
        steps_t = torch.from_numpy(steps_arr).to(self.dev)

        # Beam search, advancing all pairs one depth at a time.
        Bw = max(1, int(cfg.beam_width))
        w0 = min(Bw, C)
        top_v, top_i = torch.topk(pk_t, w0, dim=1)
        beam = torch.full((P, w0, Dmax), -1, dtype=torch.long, device=self.dev)
        beam[:, :, 0] = torch.gather(pool_t, 1, top_i)
        beam_k = top_v.clone()
        beam_k[beam[:, :, 0] < 0] = -float("inf")
        best = beam[:, 0].clone()
        best_k = beam_k[:, 0].clone()
        length = torch.ones(P, dtype=torch.long, device=self.dev)
        done = (best_k >= EXIT_KEY) | (steps_t <= 1)
        d = 1
        while d < Dmax:
            act = torch.nonzero(~done & (steps_t > d)).flatten()
            if act.numel() == 0:
                break
            W = beam.shape[1]
            b_sets = beam[act][:, :, :d]                         # (Pa, W, d)
            b_ok = beam_k[act] > -float("inf")                    # (Pa, W)
            pl = pool_t[act]                                      # (Pa, C)
            member = (b_sets[:, :, :, None] == pl[:, None, None, :]).any(2)  # (Pa, W, C)
            valid = b_ok[:, :, None] & (pl[:, None, :] >= 0) & ~member
            h_b = self.codes[b_sets.clamp(min=0)].masked_fill(b_sets < 0, 0).sum(2)  # (Pa, W)
            h = h_b[:, :, None] + self.codes[pl.clamp(min=0)][:, None, :]         # (Pa, W, C)
            Pa = act.numel()
            flat_valid = valid.reshape(Pa, -1)
            hflat = h.reshape(Pa, -1).clone()
            sentinel = -torch.arange(1, hflat.shape[1] + 1, device=self.dev)[None, :].expand(Pa, -1)
            hflat = torch.where(flat_valid, hflat, sentinel)
            hs, hi = torch.sort(hflat, dim=1, stable=True)
            dup_sorted = torch.zeros_like(hs, dtype=torch.bool)
            dup_sorted[:, 1:] = hs[:, 1:] == hs[:, :-1]
            dup = torch.zeros_like(dup_sorted)
            dup.scatter_(1, hi, dup_sorted)
            flat_valid = flat_valid & ~dup
            new_sets = torch.cat(
                [b_sets[:, :, None, :].expand(-1, -1, C, -1), pl[:, None, :, None].expand(-1, W, -1, 1)], dim=3
            ).reshape(Pa, W * C, d + 1)
            pi, ci = torch.nonzero(flat_valid, as_tuple=True)
            cand_k = torch.full((Pa, W * C), -float("inf"), dtype=torch.float64, device=self.dev)
            if pi.numel():
                kv = self._keys(act[pi], new_sets[pi, ci], k)[0]
                cand_k[pi, ci] = kv
            next_w = Bw if d + 1 < int(cfg.beam_depth) else 1
            next_w = min(next_w, W * C)
            nv, ni = torch.topk(cand_k, next_w, dim=1)
            nb = torch.full((Pa, next_w, Dmax), -1, dtype=torch.long, device=self.dev)
            nb[:, :, : d + 1] = torch.gather(new_sets, 1, ni[:, :, None].expand(-1, -1, d + 1))
            # Shrink the beam tensors when the width changes.
            if next_w != beam.shape[1]:
                beam = beam[:, :next_w].clone()
                beam_k = beam_k[:, :next_w].clone()
            beam[act] = nb
            beam_k[act] = nv
            no_cand = nv[:, 0] == -float("inf")
            upd = act[~no_cand]
            best[upd] = nb[~no_cand, 0]
            best_k[upd] = nv[~no_cand, 0]
            length[upd] = d + 1
            done[act[no_cand]] = True
            done[upd] = done[upd] | (best_k[upd] >= EXIT_KEY)
            d += 1
        secs["beam"] = time.perf_counter() - t0 - secs["stage1"] - secs["screen"]
        ev["beam"] = self.n_eval - sum(ev.values())

        sel = best.clone()                     # (P, Dmax) padded with -1
        exited = best_k >= EXIT_KEY
        cur_k = best_k.clone()

        # Backward pruning of exited sets to a 1-minimal core.
        ar = torch.arange(Dmax, device=self.dev)
        prunable = exited & (length > 1)
        while True:
            act = torch.nonzero(prunable & (length > 1)).flatten()
            if act.numel() == 0:
                break
            Pa = act.numel()
            red = sel[act][:, None, :].expand(-1, Dmax, -1).clone()  # row i = set without slot i
            red[:, ar, ar] = -1
            pos_ok = ar[None, :] < length[act][:, None]
            pi, ii = torch.nonzero(pos_ok, as_tuple=True)
            rk = torch.full((Pa, Dmax), -float("inf"), dtype=torch.float64, device=self.dev)
            kv = self._keys(act[pi], red[pi, ii], k)[0]
            rk[pi, ii] = kv
            rk[rk < EXIT_KEY] = -float("inf")          # keep only reductions that still exit
            bv, bi = rk.max(dim=1)
            ok = bv > -float("inf")
            prunable[act[~ok]] = False
            if not bool(ok.any()):
                break
            a_ok = act[ok]
            drop = bi[ok]
            rows = sel[a_ok]
            keep_order = torch.argsort((ar[None, :] == drop[:, None]).to(torch.long) * 2 * Dmax + ar[None, :], dim=1)
            rows = torch.gather(rows, 1, keep_order)
            new_len = length[a_ok] - 1
            rows[ar[None, :] >= new_len[:, None]] = -1
            sel[a_ok] = rows
            length[a_ok] = new_len
            cur_k[a_ok] = bv[ok]
        exited = cur_k >= EXIT_KEY
        secs["prune"] = time.perf_counter() - t0 - sum(secs.values())
        ev["prune"] = self.n_eval - sum(ev.values())

        # Greedy fill up to the step budget.
        if cfg.fill == "greedy":
            while True:
                act = torch.nonzero(length < steps_t).flatten()
                if act.numel() == 0:
                    break
                Pa = act.numel()
                base = sel[act]
                pl = pool_t[act]
                member = (base[:, :, None] == pl[:, None, :]).any(1)
                valid = (pl >= 0) & ~member
                cand = base[:, None, :].expand(-1, C, -1).clone()
                L_a = length[act]
                cand[torch.arange(Pa, device=self.dev)[:, None], torch.arange(C, device=self.dev)[None, :], L_a[:, None].expand(-1, C)] = pl
                pi, ci = torch.nonzero(valid, as_tuple=True)
                ck = torch.full((Pa, C), -float("inf"), dtype=torch.float64, device=self.dev)
                if pi.numel():
                    kv = self._keys(act[pi], cand[pi, ci], k)[0]
                    ck[pi, ci] = kv
                bv, bi = ck.max(dim=1)
                ok = bv > -float("inf")
                if not bool(ok.any()):
                    break
                a_ok = act[ok]
                sel[a_ok, length[a_ok]] = pl[ok, bi[ok]]
                length[a_ok] += 1
                cur_k[a_ok] = bv[ok]
                stuck = act[~ok]
                steps_t[stuck] = length[stuck]
        secs["fill"] = time.perf_counter() - t0 - sum(secs.values())
        ev["fill"] = self.n_eval - sum(ev.values())

        # 1-swap refinement for sets that never exited.
        for _ in range(int(cfg.swap_rounds)):
            act = torch.nonzero((cur_k < EXIT_KEY) & (length == steps_t) & (length > 0)).flatten()
            if act.numel() == 0:
                break
            Pa = act.numel()
            base = sel[act]
            pl = pool_t[act]
            member = (base[:, :, None] == pl[:, None, :]).any(1)
            valid_c = (pl >= 0) & ~member                         # (Pa, C)
            pos_ok = ar[None, :] < length[act][:, None]          # (Pa, Dmax)
            valid = pos_ok[:, :, None] & valid_c[:, None, :]      # (Pa, Dmax, C)
            cand = base[:, None, None, :].expand(-1, Dmax, C, -1).clone()
            cand[:, ar, :, ar] = pl[:, None, :].expand(-1, Dmax, -1).permute(1, 0, 2)
            pi, di, ci = torch.nonzero(valid, as_tuple=True)
            ck = torch.full((Pa, Dmax, C), -float("inf"), dtype=torch.float64, device=self.dev)
            if pi.numel():
                kv = self._keys(act[pi], cand[pi, di, ci], k)[0]
                ck[pi, di, ci] = kv
            bv, bi = ck.reshape(Pa, -1).max(dim=1)
            better = bv > cur_k[act]
            if not bool(better.any()):
                break
            a_b = act[better]
            sel[a_b] = cand.reshape(Pa, Dmax * C, Dmax)[better, bi[better]]
            cur_k[a_b] = bv[better]
        secs["swap"] = time.perf_counter() - t0 - sum(secs.values())
        ev["swap"] = self.n_eval - sum(ev.values())

        sel_np = sel.cpu().numpy()
        len_np = length.cpu().numpy()
        orders = []
        for p in range(P):
            s = [int(x) for x in sel_np[p, : len_np[p]] if x >= 0]
            chosen = set(s)
            orders.append(np.asarray(s + [int(j) for j in stage1[p] if int(j) not in chosen], dtype=np.int64))

        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        secs["total"] = time.perf_counter() - t0
        return SearchResult(orders=orders, one_shot_orders=one_shot, seconds=secs, n_evaluated_sets=self.n_eval, stage_evals=ev)


class GPUSearchRunner:
    """One GPU engine and search per graph.

    `setup_sec` is the engine precompute plus kernel warm-up; it is paid once per graph, not per
    explanation.
    """

    def __init__(self, model, graph, score_cache, dtype: torch.dtype = torch.float32, warmup: bool = True):
        t0 = time.perf_counter()
        self.engine = GPUDeltaEngine(model, graph, dtype=dtype)
        self.precompute_sec = time.perf_counter() - t0
        self.search = VectorizedCounterfactualSearch(self.engine, graph, score_cache)
        self.warmup_sec = self.search.warmup(cfg=FULL_CONFIG) if warmup else 0.0
        self.setup_sec = self.precompute_sec + self.warmup_sec

    def explain(self, pairs, top_k: int, max_steps, cfg: SearchConfig) -> SearchResult:
        return self.search.run(pairs, top_k=top_k, max_steps=max_steps, cfg=cfg)


def gpu_search_available(graph=None) -> bool:
    if not torch.cuda.is_available():
        return False
    if graph is not None and (int(graph.n_items) > 8_000 or int(graph.n_users) * int(graph.n_items) > 25_000_000):
        return False
    return True
