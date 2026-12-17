# Experimental Results Report — Post-hoc Explanations for Graph-based Recommenders

## 1. Backbone Performance and Full-History Removal Ceiling (MovieLens 100K, `u1.base` / `u1.test`)

- **LightGCN (`L=3, d=64, seed=2020`)**: `Recall@20 = 0.2775`, `Precision@20 = 0.3887`, `NDCG@20 = 0.4802`
- **Full-history removal ceiling (without retraining)**: removing all of a user's edges pushes **`38.3%`** of Top-20 recommendations out of Top-20 (`23.2%` for Ranks 1–10 vs. `58.9%` for Boundary Ranks 15–20; mean user-embedding cosine `0.966` due to layer-0 own term $\alpha_0 e_u^0$).

## 2. Score Terms (Eq. 3) versus Rank Changes

- **Equation (3) exactness**: max numerical error `3.55e-15`
- **Score-drop without rank-drop rate**: **`89.5%`** of single-edge deletions that lower $\hat{y}_{ui}$ fail to worsen $i$'s rank (`83.6%` unchanged, `5.9%` rank actually *improves*).
- **Top-1 disagreement between Score Terms Eq. (3) and true Rank Drop**: **`17.6%`**.

## 3. Main Comparison on MovieLens 100K (`K = 20`): Deletion Success Rate, Rank Drop, Minimal Size & Efficiency

### 3a. Deletion Success Rate (Top-20 Exit Rate, %)

| Method | $m=1$ | $m=2$ | $m=3$ | $m=5$ | $m=10$ |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 17.6% | 20.4% | 23.6% | 29.6% | 41.2% |
| Leave-One-Out | 17.6% | 19.2% | 21.2% | 27.6% | 34.8% |
| CoSRec | 17.2% | 20.0% | 20.8% | 24.8% | 33.2% |
| Score Terms (Eq. 3) | 15.6% | 19.6% | 20.4% | 28.8% | 37.2% |
| GNNExplainer | 11.2% | 14.4% | 17.2% | 20.0% | 26.8% |
| Embedding Similarity | 10.4% | 13.2% | 12.8% | 18.0% | 23.2% |
| Random | 3.2% | 5.6% | 6.0% | 8.4% | 9.2% |

### 3b. Mean Rank Deterioration ($\Delta r = r_{-S}(u,i) - r_{\mathcal{G}}(u,i)$)

| Method | $m=1$ | $m=2$ | $m=3$ | $m=5$ | $m=10$ |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 0.90 | 1.56 | 2.21 | 3.33 | 6.12 |
| Leave-One-Out | 1.07 | 1.55 | 2.11 | 3.13 | 5.57 |
| CoSRec | 0.74 | 1.26 | 1.72 | 2.63 | 4.72 |
| Score Terms (Eq. 3) | 0.88 | 1.52 | 2.12 | 3.20 | 5.67 |
| GNNExplainer | 0.39 | 0.72 | 1.13 | 1.87 | 3.74 |
| Embedding Similarity | 0.33 | 0.51 | 0.70 | 1.30 | 2.59 |
| Random | -0.06 | 0.02 | -0.02 | 0.05 | 0.17 |

### 3c. Minimal Explanation Size ($m^* \le 10$), Failure Rate at $m=10$, and Runtime Efficiency

| Method | Success ($m \le 10$) | Failure Rate ($m=10$) | Mean $m^*$ (exited) | Penalised Mean $m^*$ | Time / Explanation |
|---|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 42.0% | 58.0% | 3.81 | 7.98 | 1.85 ms |
| Leave-One-Out | 36.4% | 63.6% | 3.43 | 8.24 | 6.45 ms |
| CoSRec | 34.0% | 66.0% | 3.41 | 8.42 | 65.01 ms |
| Score Terms (Eq. 3) | 38.4% | 61.6% | 3.76 | 8.22 | 0.16 ms |
| GNNExplainer | 28.0% | 72.0% | 3.49 | 8.90 | 77.31 ms |
| Embedding Similarity | 24.8% | 75.2% | 3.55 | 9.15 | 0.12 ms |
| Random | 15.2% | 84.8% | 3.82 | 9.91 | 0.12 ms |

## 4. List-Length Sensitivity $K \in \{1, 10, 20, 50\}$ (Exit Rate at $m = 5$; $K=1$ matches CoSRec `Success@1`)

| Method | Exit@1 ($m=5$) | Exit@10 ($m=5$) | Exit@20 ($m=5$) | Exit@50 ($m=5$) |
|---|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 54.0% | 39.2% | 30.0% | 28.3% |
| Leave-One-Out | 36.0% | 33.3% | 27.5% | 26.7% |
| CoSRec | 50.0% | 30.8% | 26.7% | 24.2% |
| Score Terms (Eq. 3) | 36.0% | 31.7% | 27.5% | 26.7% |
| Embedding Similarity | 12.0% | 19.2% | 20.0% | 20.8% |
| Random | 8.0% | 8.3% | 7.5% | 7.5% |

## 5. Second Recommender Model: SimGCL (`Recall@20 = 0.2519`, `NDCG@20 = 0.4442`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 18.0% | 24.7% | 34.0% | 47.3% | 52.0% | 7.61 | 2.13 ms |
| Leave-One-Out | 18.0% | 22.0% | 29.3% | 40.7% | 58.0% | 8.05 | 6.86 ms |
| CoSRec | 16.7% | 21.3% | 28.7% | 35.3% | 64.0% | 8.22 | 59.03 ms |
| Score Terms (Eq. 3) | 14.7% | 20.7% | 27.3% | 40.7% | 58.0% | 8.06 | 0.27 ms |
| Embedding Similarity | 12.0% | 17.3% | 22.0% | 33.3% | 65.3% | 8.59 | 0.23 ms |
| Random | 3.3% | 6.7% | 9.3% | 12.0% | 84.0% | 9.99 | 0.12 ms |

## 6. RQ4 — Propagation Depth Sweep $L \in \{1, 2, 3, 4\}$

| Layers $L$ | Recall@20 | NDCG@20 | Beam+Swap LOO Exit ($m=5$) | Leave-One-Out Exit ($m=5$) | CoSRec Exit ($m=5$) | Score Eq.(3) Exit ($m=5$) | Emb. Sim. Exit ($m=5$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2773 | 0.4810 | 24.7% | 22.7% | 20.7% | 21.3% | 12.0% |
| 2 | 0.3003 | 0.5199 | 26.7% | 24.0% | 22.7% | 21.3% | 17.3% |
| 3 | 0.2984 | 0.5225 | 26.0% | 21.3% | 22.7% | 20.0% | 9.3% |
| 4 | 0.2913 | 0.5124 | 25.3% | 20.7% | 20.7% | 18.7% | 10.7% |

## 7. Sparsity Extension: Gowalla (`density = 0.00084`, `Recall@20 = 0.1455`, `NDCG@20 = 0.1254`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 16.0% | 27.0% | 31.0% | 34.0% | 12.98 | 61.0% | 7.93 | 585.61 ms |
| Leave-One-Out | 16.0% | 21.0% | 27.0% | 30.0% | 11.06 | 66.0% | 8.21 | 60.99 ms |
| CoSRec | 14.0% | 21.0% | 24.0% | 26.0% | 7.20 | 69.0% | 8.49 | 1564.14 ms |
| Score Terms (Eq. 3) | 12.0% | 20.0% | 19.0% | 26.0% | 9.86 | 69.0% | 8.58 | 6.00 ms |
| Embedding Similarity | 6.0% | 11.0% | 19.0% | 27.0% | 9.66 | 66.0% | 8.81 | 5.57 ms |
| Random | 5.0% | 7.0% | 11.0% | 11.0% | 0.89 | 83.0% | 9.76 | 0.14 ms |

## 8. Scale Extension: MovieLens 1M (`Recall@20 = 0.2497`, `NDCG@20 = 0.3800`)

| Method | Exit@20 ($m=1$) | Exit@20 ($m=3$) | Exit@20 ($m=5$) | Exit@20 ($m=10$) | Mean $\Delta r$ ($m=10$) | Failure Rate ($m=10$) | Penalised $m^*$ | Time / Expl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Leave-One-Out (Beam+Swap) | 20.0% | 23.0% | 26.0% | 31.0% | 3.38 | 69.0% | 8.34 | 3.00 ms |
| Leave-One-Out | 20.0% | 22.0% | 26.0% | 30.0% | 3.42 | 70.0% | 8.46 | 35.48 ms |
| CoSRec | 20.0% | 23.0% | 25.0% | 29.0% | 2.92 | 71.0% | 8.45 | 1603.17 ms |
| Score Terms (Eq. 3) | 11.0% | 22.0% | 25.0% | 30.0% | 3.30 | 70.0% | 8.59 | 1.80 ms |
| Embedding Similarity | 5.0% | 13.0% | 15.0% | 18.0% | 1.34 | 81.0% | 9.56 | 2.03 ms |
| Random | 3.0% | 7.0% | 7.0% | 8.0% | 0.06 | 86.0% | 10.00 | 0.12 ms |

## 9. Frozen Propagation vs. Full Counterfactual Retraining Check

- **Sample**: `5` recommendations, $m = 3$, retrained for `200` epochs.
- **Leave-One-Out ($S$)**: Frozen mean rank drop = **`0.00`** (exit `0.0%`) vs. Retrained mean rank drop = **`0.80`** (exit `20.0%`).
- **Random ($S_{\text{rand}}$)**: Frozen mean rank drop = `-0.20` vs. Retrained mean rank drop = `-0.40`.

## 10. Example Explanations (MovieLens 100K)

- "Dave (1993)" is recommended to you because you interacted with "Trial and Error (1997)", and "North (1994)". [Rank: 20 -> 21 (+1), exits Top-20] (User #647; at m=2, CoSRec moves rank to 21, Emb. Sim. to 20, Score Eq.3 to 20.)
- "Psycho (1960)" is recommended to you because you interacted with "Around the World in 80 Days (1956)", and "Manhattan (1979)". [Rank: 20 -> 21 (+1), exits Top-20] (User #747; at m=2, CoSRec moves rank to 21, Emb. Sim. to 20, Score Eq.3 to 20.)
