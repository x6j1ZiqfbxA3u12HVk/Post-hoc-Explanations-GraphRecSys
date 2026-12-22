# Experimental Results Report — Post-hoc Explanations for Graph-based Recommenders

> Raw output of `experiments.run_experiment`. "Leave-One-Out (Beam+Swap)" is Beam+Swap in the paper.
> Sections 4 and 6 use $m = 5$, and section 4 only 120 recommendations for $K \ge 10$, so they differ from
> the tables in the paper, which use $m = 10$. Times are for batches on the GPU, while the paper reports
> CPU times. The README lists the file behind each table of the paper.

## 1. Backbone Performance and Full-History Removal Ceiling (MovieLens 100K, `u1.base` / `u1.test`)

- **LightGCN (`L=3, d=64, seed=2020`)**: `Recall@20 = 0.2984`, `Precision@20 = 0.4243`, `NDCG@20 = 0.5161`
- **Full-history removal ceiling (without retraining)**: removing all of a user's edges pushes **`35.6%`** of Top-20 recommendations out of Top-20 (`21.9%` for Ranks 1–10 vs. `55.5%` for Boundary Ranks 15–20; mean user-embedding cosine `0.954` due to layer-0 own term $\alpha_0 e_u^0$).

## 2. Score Terms (Eq. 3) versus Rank Changes

- **Equation (3) exactness**: max numerical error `3.55e-15`
- **Score-drop without rank-drop rate**: **`90.0%`** of single-edge deletions that lower $\hat{y}_{ui}$ fail to worsen $i$'s rank (`82.6%` unchanged, `7.4%` rank actually *improves*).
- **Top-1 disagreement between Score Terms Eq. (3) and true Rank Drop**: **`21.8%`**.

## 3. Main Comparison on MovieLens 100K (`K = 20`): Deletion Success Rate, Rank Drop, Minimal Size & Efficiency

### 3a. Deletion Success Rate (Top-20 Exit Rate, %)

| Method | $m=1$ | $m=2$ | $m=3$ | $m=5$ | $m=10$ |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 16.4% | 22.0% | 25.4% | 30.0% | 40.8% |
| Leave-One-Out | 16.4% | 19.0% | 22.6% | 27.2% | 34.0% |
| CoSRec | 15.0% | 19.2% | 22.4% | 25.8% | 32.2% |
| Score Terms (Eq. 3) | 12.2% | 17.4% | 22.2% | 27.0% | 34.0% |
| GNNExplainer | 8.0% | 12.2% | 15.0% | 19.4% | 25.6% |
| Embedding Similarity | 5.4% | 9.6% | 12.2% | 15.0% | 22.8% |
| Random | 4.2% | 5.6% | 5.4% | 6.8% | 9.8% |

### 3b. Mean Rank Deterioration ($\Delta r = r_{-S}(u,i) - r_{\mathcal{G}}(u,i)$)

| Method | $m=1$ | $m=2$ | $m=3$ | $m=5$ | $m=10$ |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 0.90 | 1.68 | 2.37 | 3.62 | 6.57 |
| Leave-One-Out | 1.07 | 1.67 | 2.24 | 3.38 | 6.02 |
| CoSRec | 0.69 | 1.35 | 1.90 | 2.89 | 5.22 |
| Score Terms (Eq. 3) | 0.79 | 1.52 | 2.14 | 3.26 | 5.88 |
| GNNExplainer | 0.30 | 0.69 | 1.04 | 1.71 | 3.63 |
| Embedding Similarity | 0.23 | 0.51 | 0.79 | 1.30 | 2.87 |
| Random | 0.02 | 0.04 | 0.12 | 0.15 | 0.47 |

### 3c. Minimal Explanation Size ($m^* \le 10$), Failure Rate at $m=10$, and Runtime Efficiency

| Method | Success ($m \le 10$) | Failure Rate ($m=10$) | Mean $m^*$ (exited) | Penalised Mean $m^*$ | Time / Explanation |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 41.8% | 58.2% | 3.69 | 7.95 | 7.83 ms |
| Leave-One-Out | 35.4% | 64.6% | 3.31 | 8.28 | 6.75 ms |
| CoSRec | 34.2% | 65.8% | 3.24 | 8.35 | 62.52 ms |
| Score Terms (Eq. 3) | 35.6% | 64.4% | 3.57 | 8.36 | 0.10 ms |
| GNNExplainer | 27.2% | 72.8% | 3.60 | 8.99 | 121.80 ms |
| Embedding Similarity | 25.0% | 75.0% | 4.28 | 9.32 | 0.06 ms |
| Random | 13.6% | 86.4% | 3.78 | 10.02 | 0.11 ms |

## 4. List-Length Sensitivity $K \in \{1, 10, 20, 50\}$ (Exit Rate at $m = 5$; $K=1$ matches CoSRec `Success@1`)

| Method | Exit@1 ($m=5$) | Exit@10 ($m=5$) | Exit@20 ($m=5$) | Exit@50 ($m=5$) |
|---|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 41.0% | 31.7% | 25.8% | 26.7% |
| Leave-One-Out | 28.0% | 28.3% | 24.2% | 26.7% |
| CoSRec | 41.0% | 25.0% | 24.2% | 24.2% |
| Score Terms (Eq. 3) | 27.0% | 25.8% | 24.2% | 25.0% |
| Embedding Similarity | 11.0% | 10.8% | 13.3% | 20.8% |
| Random | 4.0% | 4.2% | 10.0% | 11.7% |

## 5. Second Recommender Model: SimGCL (`Recall@20 = 0.2971`, `NDCG@20 = 0.5185`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 13.3% | 18.7% | 24.0% | 34.0% | 65.3% | 8.61 | 2.29 ms |
| Leave-One-Out | 13.3% | 18.0% | 20.7% | 28.0% | 72.0% | 8.86 | 8.12 ms |
| CoSRec | 12.7% | 14.7% | 20.0% | 26.0% | 72.7% | 8.93 | 57.20 ms |
| Score Terms (Eq. 3) | 11.3% | 16.7% | 18.7% | 27.3% | 72.0% | 8.92 | 0.23 ms |
| Embedding Similarity | 5.3% | 8.0% | 11.3% | 18.0% | 79.3% | 9.79 | 0.18 ms |
| Random | 3.3% | 4.7% | 6.0% | 8.0% | 90.0% | 10.29 | 0.12 ms |

## 6. RQ4 — Propagation Depth Sweep $L \in \{1, 2, 3, 4\}$

| Layers $L$ | Recall@20 | NDCG@20 | Beam+Swap LOO Exit ($m=5$) | Leave-One-Out Exit ($m=5$) | CoSRec Exit ($m=5$) | Score Eq.(3) Exit ($m=5$) | Emb. Sim. Exit ($m=5$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2884 | 0.5084 | 23.3% | 18.7% | 20.7% | 18.0% | 8.0% |
| 2 | 0.3003 | 0.5199 | 26.7% | 24.0% | 22.7% | 21.3% | 17.3% |
| 3 | 0.2984 | 0.5161 | 25.3% | 23.3% | 20.0% | 22.0% | 10.7% |
| 4 | 0.2998 | 0.5221 | 25.3% | 22.7% | 22.0% | 22.0% | 12.0% |

## 7. Sparsity Extension: Gowalla (`density = 0.00084`, `Recall@20 = 0.1455`, `NDCG@20 = 0.1254`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 16.0% | 27.0% | 31.0% | 34.0% | 12.98 | 61.0% | 7.93 | 483.33 ms |
| Leave-One-Out | 16.0% | 21.0% | 27.0% | 30.0% | 11.06 | 66.0% | 8.21 | 48.80 ms |
| CoSRec | 14.0% | 21.0% | 24.0% | 26.0% | 7.20 | 69.0% | 8.49 | 1491.60 ms |
| Score Terms (Eq. 3) | 12.0% | 20.0% | 19.0% | 26.0% | 9.86 | 69.0% | 8.58 | 5.20 ms |
| Embedding Similarity | 6.0% | 11.0% | 19.0% | 27.0% | 9.66 | 66.0% | 8.81 | 5.17 ms |
| Random | 5.0% | 7.0% | 11.0% | 11.0% | 0.89 | 83.0% | 9.76 | 0.11 ms |

## 8. Scale Extension: MovieLens 1M (`Recall@20 = 0.2497`, `NDCG@20 = 0.3800`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 20.0% | 23.0% | 26.0% | 31.0% | 3.38 | 69.0% | 8.34 | 2.66 ms |
| Leave-One-Out | 20.0% | 22.0% | 26.0% | 30.0% | 3.42 | 70.0% | 8.46 | 33.53 ms |
| CoSRec | 20.0% | 23.0% | 25.0% | 29.0% | 2.92 | 71.0% | 8.45 | 1618.04 ms |
| Score Terms (Eq. 3) | 11.0% | 22.0% | 25.0% | 30.0% | 3.30 | 70.0% | 8.59 | 2.86 ms |
| Embedding Similarity | 5.0% | 13.0% | 15.0% | 18.0% | 1.34 | 81.0% | 9.56 | 2.70 ms |
| Random | 3.0% | 7.0% | 7.0% | 8.0% | 0.06 | 86.0% | 10.00 | 0.11 ms |

## 9. Frozen Propagation vs. Full Counterfactual Retraining Check

- **Sample**: `10` recommendations, $m = 3$, retrained for `500` epochs.
- **Leave-One-Out ($S$)**: Frozen mean rank drop = **`6.50`** (exit `30.0%`) vs. Retrained mean rank drop = **`53.80`** (exit `90.0%`).
- **Random ($S_{\text{rand}}$)**: Frozen mean rank drop = `0.20` vs. Retrained mean rank drop = `5.60`.

## 10. Example Explanations (MovieLens 100K)

- "Seven Years in Tibet (1997)" is recommended to you because you interacted with "Fly Away Home (1996)", and "George of the Jungle (1997)". [Rank: 20 -> 21 (+1), exits Top-20] (User #29; at m=2, CoSRec moves rank to 21, Emb. Sim. to 20, Score Eq.3 to 20.)
- "Rainmaker, The (1997)" is recommended to you because you interacted with "Winter Guest, The (1997)", and "Mrs. Dalloway (1997)". [Rank: 15 -> 23 (+8), exits Top-20] (User #33; at m=2, CoSRec moves rank to 23, Emb. Sim. to 16, Score Eq.3 to 19.)
- "Mrs. Brown (Her Majesty, Mrs. Brown) (1997)" is recommended to you because you interacted with "Welcome To Sarajevo (1997)", and "Kolya (1996)". [Rank: 20 -> 26 (+6), exits Top-20] (User #85; at m=2, CoSRec moves rank to 21, Emb. Sim. to 20, Score Eq.3 to 20.)
- "Everyone Says I Love You (1996)" is recommended to you because you interacted with "The Deadly Cure (1996)", and "Soul Food (1997)". [Rank: 15 -> 22 (+7), exits Top-20] (User #287; at m=2, CoSRec moves rank to 22, Emb. Sim. to 14, Score Eq.3 to 18.)
- "Spitfire Grill, The (1996)" is recommended to you because you interacted with "Emma (1996)", and "Father of the Bride Part II (1995)". [Rank: 20 -> 23 (+3), exits Top-20] (User #305; at m=2, CoSRec moves rank to 20, Emb. Sim. to 19, Score Eq.3 to 18.)
- "Hot Shots! Part Deux (1993)" is recommended to you because you interacted with "Cabin Boy (1994)", and "Carpool (1996)". [Rank: 20 -> 21 (+1), exits Top-20] (User #335; at m=2, CoSRec moves rank to 20, Emb. Sim. to 20, Score Eq.3 to 20.)
