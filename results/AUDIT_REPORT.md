# Complete Research Project Audit: Post-hoc Explanations for Graph-Based Recommender Systems

**Audited Repository State**: `main` branch (`commit ecaf478`)  
**Audit Scope**: Full read-only forensic inspection of all 39 Python modules, `config.py`, `README.md`, Git commit/branch history (`main`, `origin/backup/friend-implementation`, `origin/backup/current-working-implementation`), all 8 saved model checkpoints in `checkpoints/`, all generated CSV/JSON/Markdown/PDF outputs in `results/`, live deterministic re-execution, and paired statistical significance tests.

---

## 1. Executive Summary

1. **All supervisor research requirements are implemented, executed, and verified (`40/40` pytest tests passing)**:
   - **Explanation methods**: Standard `Leave-One-Out` (exact paper one-shot rank-perturbation formulation), `Leave-One-Out (Beam+Swap)` (joint multi-edge counterfactual extension), the **4 core baselines** (`Random`, `Embedding Similarity`, `Score Terms (Eq. 3)`, `CoSRec`), and optional factual baseline `GNNExplainer` (plus `Gradient Saliency` implemented and tested, omitted from tables per supervisor guidance).
   - **Evaluation metrics**: Deletion Success Rate (`Top-K Exit Rate`), `Mean Rank Deterioration`, `Minimal Explanation Size m*` (`m = 1..10` step-by-step prefix evaluation with both conditional mean over exited cases, penalized mean assigning `11` to failures, and `Failure Rate at m = 10`), and `Time per Explanation` (`ms/expl`), across $K = 20$ (main) and $K \in \{1, 10, 20, 50\}$ (sensitivity).
   - **Models & Datasets**: Primary `LightGCN` + second contrastive graph model `SimGCL` across **MovieLens 100K** (core), **Gowalla** (75× sparser extension), and **MovieLens 1M** (10× scale extension).
2. **Full 943-user training graph confirmed (Configuration A)**:
   - Every MovieLens 100K model and checkpoint in `checkpoints/` was trained on **all `943` users, all `1,682` items, and all `80,000` official `u1.base` training interactions** (verified directly from checkpoint tensor shapes `embedding_user.weight = (943, 64)` and `embedding_item.weight = (1682, 64)`).
   - `MAX_USERS` **does not exist** anywhere in `main` or in the Git commit history. `--n-users` controls *only* how many eligible users are sampled at inference time to run the deletion test (`50` users × `5` targets = `250` recommendations in the main table).
3. **Forensic resolution of yesterday's `<10%` baseline results**:
   - Branch `origin/backup/friend-implementation` (`commit 7f85892`) contains `results/real_experiment_v2_summary.csv`, where all methods had `<10%` deletion success (`LOO: 4.75%`, `Score Terms: 4.50%`, `CoSRec: 7.25%` at $m=10$).
   - Direct inspection of `7f85892:results/real_experiment_v2.csv` proves that script loaded a **different, under-trained external checkpoint** (`LightGCN-PyTorch/code/checkpoints/lgn-ml-100k-3-64.pth.tar`, where top-20 scores were `3.04–3.73` vs. `8.0–9.3` in converged 1000-epoch LightGCN). In an early-epoch popularity-collapsed model, nearly all users receive global blockbusters whose scores drop proportionally together without swapping ranks (`rank_drop = 0.12` even at Rank 20). That script also had a **sign bug** in `Score Terms` (`-np.abs(terms)`, sorting negative contributors to the top).
4. **Final Verdict**: **Zero mandatory reruns are needed.** Every number in `results/RESULTS_REPORT.md`, `results/*.csv`, and `results/experiment_results.json` matches the current codebase and reproduces bit-for-bit on live re-execution.

---

## 2. Complete Repository Architecture & Execution Pipeline

Tracing the exact execution path of `python -m experiments.run_experiment`:

| Pipeline Step | File & Function | Exact Lines & Verified Behavior |
|---|---|---|
| **1. Dataset loading** | `data/movielens100k.py` :: `load_movielens_split`<br>`data/gowalla.py` :: `load_gowalla_split`<br>`data/movielens1m.py` :: `load_movielens_1m_split` | `movielens100k.py:112-124` loads `u1.base` & `u1.test`; `gowalla.py:72-92` loads official LightGCN `train.txt`/`test.txt`; `movielens1m.py:49-110` loads `ratings.dat` & splits 80/20 per user (`seed=2020`). |
| **2. Data preprocessing** | `data/movielens100k.py` :: `validate_split` | `movielens100k.py:85-109` asserts zero duplicates, zero missing values, zero train/test overlap (`p_train & p_test == set()`), `80,000` train + `20,000` test = `100,000`, and every user has $\ge 1$ training edge (`min_train_degree = 4`). |
| **3. User & item ID mapping** | `data/movielens100k.py` :: `read_ratings`<br>`data/movielens1m.py` :: `load_movielens_1m_split` | `movielens100k.py:66-71` subtracts `1` once (`0..942`, `0..1681`). `movielens1m.py:74-80` maps sorted unique IDs to `0..6039` and `0..3705`. Gowalla IDs are already `0`-based (`0..29857`, `0..40980`). |
| **4. Graph construction** | `models/lightgcn.py` :: `Graph.__init__`, `Graph.from_dataframe` | `lightgcn.py:20-70` builds CSR matrix `R` of shape `(|U|, |I|)` **from `train_df` only**, sums duplicates, sets `R.data[:] = 1.0` (all ratings 1–5 treated as binary implicit edges), and computes `bipartite_norm` $\tilde{R} = D_U^{-1/2} R D_I^{-1/2}$ (`lines 122-141`) and `norm_adj` $\tilde{A} = D^{-1/2} A D^{-1/2}$ (`lines 196-208`). |
| **5. Model initialization** | `models/torch_lightgcn.py` :: `TorchLightGCN.__init__`<br>`models/simgcl.py` :: `TorchSimGCL.__init__` | `torch_lightgcn.py:98-120` sets `torch.manual_seed(2020)` and initializes `embedding_user` and `embedding_item` with $\mathcal{N}(0, 0.1^2)$, $d=64, L=3$, uniform layer weight $\alpha = 1/(L+1) = 0.25$. |
| **6. Model training** | `training/train.py` :: `train_lightgcn`, `_GPUBPRSampler`, `uniform_bpr_sample` | `train.py:134-307` samples `|E|` `(u, pos, neg)` triples per epoch (redrawing negative collisions against training edges), runs mini-batches of `2048` with `Adam(lr=1e-3)`, optimizes softplus BPR + layer-0 $L_2$ ($\lambda=10^{-4}$), and adds InfoNCE contrastive loss for SimGCL. |
| **7. Checkpointing** | `experiments/run_experiment.py` :: `load_or_train_recommender` | `run_experiment.py:94-154` loads cached `.pth.tar` from `checkpoints/` if present (or trains and saves via `save_checkpoint`), then converts layer-0 weights to `models.lightgcn.LightGCN` (`float64` NumPy inference). |
| **8. Recommendation eval** | `evaluation/metrics.py` :: `evaluate_recommendations` | `metrics.py:56-106` computes all-ranking `Recall@20`, `Precision@20`, and `NDCG@20` over all users with non-empty test sets, masking training items via `scores[train_items] = -np.inf`. |
| **9. Eval-user selection** | `experiments/run_experiment.py` :: `select_evaluation_users_and_targets` | `run_experiment.py:157-175` filters eligible users (`user_degree(u) >= 10` and `n_items - user_degree(u) >= top_k`) and samples `n_users` deterministically without replacement using `np.random.default_rng(2020)`. |
| **10. Target-item selection** | `experiments/run_experiment.py` :: `select_evaluation_users_and_targets` | `run_experiment.py:177-190` computes Top-$K$ over `candidate_mask(u)` and selects `targets_per_user` evenly spaced items via `np.linspace(0, len(top_items) - 1, num=targets_per_user, dtype=int)` (for $K=20, \text{num}=5$: **initial ranks `1, 5, 10, 15, 20`**). |
| **11. Explanation ordering** | `experiments/run_experiment.py` :: `evaluate_all_methods` | `run_experiment.py:194-415` obtains a full permutation of $N_u$ from every active method on each `(user, target_item)` pair. |
| **12–13. Deletion & re-scoring** | `explanations/leave_one_out.py` :: `evaluate_joint_removal`<br>`models/lowrank_perturbation.py` :: `UserDeltaEngine` | `leave_one_out.py:482-558` jointly deletes $S_m = \text{order}[:m]$ for $m \in \{1,\dots,10\}$, recomputes exact `float64` perturbed scores (matching `Graph.without_edges` full rebuild to $\le 10^{-12}$), and ranks $i$ over the **fixed** unperturbed candidate mask $\mathcal{I}_u = \mathcal{I} \setminus N_u$. |
| **14–16. Metrics & reports** | `evaluation/metrics.py` & `experiments/run_experiment.py` | `metrics.py:109-188` aggregates deletion curves and $m^*$; `run_experiment.py:665-1000` & `plots.py` write `rq1_rq2_table.csv`, `rq3_minimal_size.csv`, `rq4_layer_sweep.csv`, `experiment_results.json`, 5 `.png`/`.pdf` figures, and `RESULTS_REPORT.md`. |

### Distinction of Evidence
- **What the code supports**: LightGCN & SimGCL training/inference; MovieLens 100K (folds 1–5), Gowalla, and MovieLens 1M; 8 explanation functions (`Leave-One-Out`, `Leave-One-Out (Beam+Swap)`, `CoSRec`, `Score Terms (Eq. 3)`, `GNNExplainer`, `Embedding Similarity`, `Random`, and `Gradient Saliency`); removal ceiling; $K$-sensitivity; $L$-layer sweep; unconfounded retraining check.
- **What the code actually executed**: Full pipeline run (`--n-users 50 --targets-per-user 5 --rq4-users 30 --sweep-epochs 300 --retrain-cases 5 --retrain-epochs 200 --include-gowalla --gowalla-epochs 40 --include-ml1m --ml1m-epochs 120`), producing all 8 checkpoints and all current files in `results/`. (`Gradient Saliency` is unit-tested in `tests/test_leave_one_out.py` and excluded from benchmark tables per supervisor instructions.)
- **What the stored results demonstrate**: Every figure and number in `results/` matches `results/experiment_results.json` and reproduces identically when re-evaluated on the stored checkpoints.
- **What cannot be verified from the repository alone**: The main checkpoint `checkpoints/lgn-ml-100k-3-64.pth.tar` (`2026-12-16 18:01`) was saved before the GPU BPR sampler was added (`_GPUBPRSampler` uses a GPU `torch.Generator` stream rather than CPU NumPy `default_rng`, so GPU- vs. CPU-trained runs have different random draws even at `seed=2020`). However, its tensor dimensions `(943, 64)` / `(1682, 64)`, Frobenius norms (`384.5 / 368.5`), and test accuracy (`Recall@20 = 0.2775, NDCG@20 = 0.4802`) are fully verified on `u1.base`/`u1.test`.

---

## 3. Exact Dataset and Graph Specifications

| Property | MovieLens 100K (`data/movielens100k.py`) | Gowalla (`data/gowalla.py`) | MovieLens 1M (`data/movielens1m.py`) |
|---|---:|---:|---:|
| **Original users** | `943` | `29,858` | `6,040` |
| **Original items** | `1,682` | `40,981` | `3,883` in `movies.dat` (`3,706` rated in `ratings.dat`) |
| **Original interactions** | `100,000` | `1,027,370` | `1,000,209` |
| **Training interactions** | **`80,000`** (`u1.base`) | **`810,128`** (LightGCN `train.txt`) | **`800,193`** (per-user 80%, `seed=2020`) |
| **Test interactions** | **`20,000`** (`u1.test`, across `459` users) | **`217,242`** (LightGCN `test.txt`, `29,858` users) | **`200,016`** (per-user 20%, `6,040` users) |
| **Users in training graph** | **`943`** (min train degree `4`, median `50.0`) | **`29,858`** | **`6,040`** |
| **Items in training graph** | **`1,682`** (`32` items have degree `0` in `u1.base`) | **`40,981`** | **`3,706`** |
| **Graph density** | `0.0630` (full) / `0.0504` (train) | `0.00084` (75× sparser than ML-100K) | `0.0447` |
| **User / item filtering** | None | None | Only the `177` movies with zero ratings in `ratings.dat` are omitted |
| **User / item ID remapping** | `user_id - 1`, `item_id - 1` (`0`-based) | Already contiguous `0`-based | Sorted unique IDs mapped to `0..6039` and `0..3705` |
| **All ratings treated as edges?** | **Yes** (1–5 stars all become `R[u,i] = 1.0`) | **Yes** (`R[u,i] = 1.0`) | **Yes** (1–5 stars all become `R[u,i] = 1.0`) |
| **Built from training edges only?** | **Yes** (`run_experiment.py:1040`) | **Yes** (`train.py:329-334`) | **Yes** (`train.py:335-340`) |
| **Test interactions excluded from propagation & leakage-free?** | **Yes** (`validate_split` enforces `train ∩ test == ∅`; `test_items` is never passed to any explanation module) | **Yes** | **Yes** |

### MovieLens 100K Graph Size vs. Evaluation Sample Size
- **Training configuration is strictly A**: All **943 users** and **1,682 items** form the training graph and embedding tables.
- **`N_USERS = 943`, `N_ITEMS = 1682`** (`data/movielens100k.py:24`): Hard constants enforced by assertions (`lines 78-79, 88-89, 100`).
- **`MAX_USERS`**: Does **not** exist anywhere in the codebase.
- **`--n-users`** (`experiments/run_experiment.py:986`): Controls **only** how many eligible users (out of `937` eligible users with $|N_u| \ge 10$ and $|\mathcal{I}_u| \ge 20$) are sampled for the inference-time explanation benchmark (`50` in the main ML-100K run = `250` recommendation pairs).

---

## 4. Exact Model Training Specifications

### LightGCN (`models/torch_lightgcn.py`, `training/train.py`, `config.py`)
- **Embedding tables**: `nn.Embedding(n_users, 64)` and `nn.Embedding(n_items, 64)`, initialized via `nn.init.normal_(..., mean=0.0, std=0.1)` with `seed=2020`.
- **Propagation**: $L = 3$ layers (swept over $L \in \{1, 2, 3, 4\}$ in RQ4), symmetric normalization $\tilde{A} = D^{-1/2} A D^{-1/2}$, no weights, no nonlinearities, no self-loops, uniform layer combination $E = \frac{1}{L+1}\sum_{l=0}^L E^{(l)}$.
- **Loss & optimizer**: `Adam(lr=0.001)`, mini-batch size `2048`, pairwise softplus BPR loss $\frac{1}{|B|}\sum \ln(1 + \exp(\hat{y}_{uj} - \hat{y}_{ui}))$ + batch layer-0 $L_2$ regularization $\lambda = 10^{-4}$.
- **Negative sampling**: `|E|` triples per epoch; uniform active user $u$, uniform positive $i \in N_u$, uniform negative $j \in \mathcal{I} \setminus N_u$ (redrawn until $R_{uj} = 0$, matching `UniformSample_original`).
- **Epochs & early stopping**: `1000` epochs for main ML-100K (`300` for RQ4 sweep, `40` for Gowalla, `120` for ML-1M), evaluated every `50` epochs (`eval_every=50`), **no early stopping** (final epoch saved).

### Verified Checkpoints on Disk (`checkpoints/`)
| Checkpoint File | Tensor Shapes (`user` / `item`) | L2 Norms (`user` / `item`) | Test `Recall@20` / `NDCG@20` |
|---|---|---:|---:|
| `lgn-ml-100k-3-64.pth.tar` (ep1000) | `(943, 64)` / `(1682, 64)` | `384.52` / `368.48` | `0.2775` / `0.4802` |
| `lgn-ml-100k-1-64-ep300.pth.tar` | `(943, 64)` / `(1682, 64)` | `199.85` / `199.39` | `0.2773` / `0.4810` |
| `lgn-ml-100k-2-64-ep300.pth.tar` | `(943, 64)` / `(1682, 64)` | `234.35` / `224.40` | `0.3003` / `0.5199` |
| `lgn-ml-100k-3-64-ep300.pth.tar` | `(943, 64)` / `(1682, 64)` | `249.94` / `239.90` | `0.2984` / `0.5225` |
| `lgn-ml-100k-4-64-ep300.pth.tar` | `(943, 64)` / `(1682, 64)` | `265.64` / `249.21` | `0.2913` / `0.5124` |
| `simgcl-ml-100k-3-64-ep300.pth.tar` | `(943, 64)` / `(1682, 64)` | `320.13` / `348.31` | `0.2519` / `0.4442` |
| `lgn-gowalla-3-64-ep40.pth.tar` | `(29858, 64)` / `(40981, 64)` | `860.34` / `762.40` | `0.1455` / `0.1254` |
| `lgn-ml-1m-3-64-ep120.pth.tar` | `(6040, 64)` / `(3706, 64)` | `734.54` / `543.70` | `0.2497` / `0.3800` |

### SimGCL (`models/simgcl.py`) & Comparability with LightGCN
- **Implementation**: Inherits `TorchLightGCN`. During training (`simgcl_loss`, `lines 108-126`), computes standard LightGCN BPR + $L_2$ loss plus two noisy views via `propagate_perturbed` (`lines 45-98`), injecting $\Delta^{(l)} = \epsilon \cdot \operatorname{normalize}(U(0,1)^d)_2 \odot \operatorname{sign}(E^{(l)})$ ($\epsilon = 0.1$) at layers $1\dots L$, averaging layers $1\dots L$ for the contrastive representation (matching official `SELFRec` SimGCL), and adding $\lambda_{\text{cl}} (\text{InfoNCE}_U + \text{InfoNCE}_I)$ over unique batch users and positive items with $\lambda_{\text{cl}} = 0.02$ and temperature $\tau = 0.2$.
- **Inference & comparability**: Uses identical `u1.base`/`u1.test`, independent training (`300` epochs), and identical LightGCN inference propagation (`layers 0..L`) and deletion evaluation. Note that SimGCL (`300` epochs, `30` eval users) is directly epoch- and sample-matched with **RQ4 LightGCN `L=3` (`300` epochs, `30` eval users)** rather than Main Section 3 LightGCN (`1000` epochs, `50` eval users).

---

## 5. Explanation-Method Implementation Audit

All methods take `(model, graph, user, target_item)`, consider **only** user $u$'s training interactions $N_u$, return a **complete permutation of $N_u$**, perform **no retraining**, and are evaluated by the **exact same `evaluate_joint_removal` deletion test**:

1. **Standard `Leave-One-Out`** (`explanations/leave_one_out.py:173-238`):
   - **One-shot single-edge rank perturbation**: For each $j \in N_u$, evaluates $\mathcal{G}_{-\{(u,j)\}}$ with recomputed user and item degrees and frozen $E^{(0)}$ (via `UserDeltaEngine`, exact to $\le 10^{-12}$ against full graph rebuild), computes $r_{-j}(u, i)$ over fixed $\mathcal{I}_u = \mathcal{I} \setminus N_u$, and orders $N_u$ descending by `(rank_drop, score_drop, -item_id)`. Matches the paper's Section 4 proposed method verbatim.
2. **`Leave-One-Out (Beam+Swap)`** (`explanations/leave_one_out.py:254-470`, GPU lockstep `explanations/vectorized_search.py:54-370`):
   - **Joint multi-edge counterfactual search**: Forms a candidate shortlist of the top-18 single-edge exit-margin movers $\cup$ top-8 Eq. (3) score contributors; runs width-3 beam search (up to depth 5) minimizing continuous exit margin $s_i - s_{(K\text{-th other})}$; backward-prunes upon Top-$K$ exit to a 1-minimal counterfactual core; greedily fills up to `max_m = 10` maximizing post-exit rank drop; runs up to 3 rounds of 1-swap refinement if not yet exited; appends remaining $N_u$ items in Stage-1 order.
3. **`Random`** (`explanations/random_baseline.py:9-20`):
   - `np.random.default_rng([seed, user, target_item]).permutation(history)` — deterministic seeded permutation per `(user, target_item)`, using neither scores nor propagation.
4. **`Embedding Similarity`** (`explanations/embedding_similarity.py:9-35`):
   - Computes inner products $e_j^\top e_i$ (`cosine=False` default, matching LightGCN's inner-product scoring space) between final propagated item embeddings $e_j$ ($j \in N_u$) and $e_i$; sorts descending with ascending item-ID tie-break.
5. **`Score Terms (Eq. 3)`** (`explanations/score_terms.py:13-59`):
   - Computes exact additive terms $c_{ui}(j) = \frac{1}{\sqrt{|N_u||N_j|}}\left(\alpha \sum_{l=1}^L e_j^{(l-1)}\right)^\top e_i$ on full $\mathcal{G}$ (verified to `3.55e-15` max error against $\hat{y}_{ui} - \alpha e_u^{(0)\top} e_i$); sorts descending by signed $c_{ui}(j)$ with zero perturbed propagations.
6. **`CoSRec`** (`explanations/cosrec.py:23-285`):
   - Optimizes a continuous user-local retention mask $P \in [0.01, 1]^{|N_u|}$ (initialized to `0.89`, `20` SGD steps on ML-100K / `10` on Gowalla & ML-1M, `lr=0.15`, grad-norm clip `2.0`) with differentiable degree recomputation ($d_u = \sum P_j$, $d_j = d_j^0 - 1 + P_j$) minimizing $2.0 \cdot \text{mean}((P-1)^2) + 1.0 \cdot (\hat{y}_{u,i} - \hat{y}_{u, i_{K+1}}) + 2\cdot 10^{-4}\|P\|_1$ against the unperturbed $(K+1)$-th boundary item; sorts ascending by $P_j$. Faithful continuous counterfactual optimization adapted to output a complete ordering of $N_u$.
7. **`GNNExplainer`** (`explanations/gnn_explainer.py:21-265`):
   - Adapts PyTorch Geometric's `GNNExplainer` (`25` Adam steps, `lr=0.06`): optimizes sigmoid masks $M = \sigma(W)$ scaling pre-normalized graph edges (`base_norm_w * M`, **degrees fixed**) on the $L$-hop computation subgraph (`hard_edge_mask = grad != 0`) under centered fidelity loss $\operatorname{softplus}(-(\hat{y}_{ui}(M) - 0.5\hat{y}_{ui})) + 0.005\sum M + 1.0\cdot H(M)$, then sorts user $u$'s incident edges descending by $M_{uj}$. Produces a **factual** (sufficiency) ordering under fixed degrees, making it a valid cross-paradigm baseline when described as factual.

---

## 6. Fairness of the Deletion Evaluation

- **Shared experimental invariants**: Every method in `evaluate_all_methods` (`experiments/run_experiment.py:194-450`) runs on the **exact same** trained recommender, training graph $\mathcal{G}$, deterministically sampled eligible users, initial Top-$K$ target items (all initially ranked $\le K$), cutoff $K$, joint deletion operator, candidate rank formula, and metric aggregator.
- **Exact graph perturbation**: Deleting $S \subseteq N_u$ removes both directions $(u, j)$ and $(j, u)$ in the symmetric bipartite adjacency, updates $d_u \leftarrow d_u - |S|$ and $d_j \leftarrow d_j - 1$ for $j \in S$, never removes edges of any other user $u' \neq u$, re-propagates frozen $E^{(0)}$ over $L$ layers in `float64`, and computes ranks over the **fixed** candidate mask $\mathcal{I}_u = \mathcal{I} \setminus N_u$ (`tests/test_rank_perturbation.py`, `tests/test_exactness_gpu.py`).
- **Isolated timing caches**: Each timed search receives an isolated memo fork (`u_cache.fork()`, `tests/test_search_and_batching.py:95-103`) so later methods never receive free cache hits from earlier methods.
- **Only difference across methods**: `Leave-One-Out (Beam+Swap)` and `CoSRec` use the target cutoff $K$ during selection (targeting the $K$-th / $(K+1)$-th boundary margin), whereas standard `Leave-One-Out`, `Score Terms (Eq. 3)`, `Embedding Similarity`, `GNNExplainer`, and `Random` produce a single cutoff-independent ordering.

---

## 7. Forensic Explanation: Why Yesterday's Baselines Were `<10%` vs. Newer Results

Git history contains the exact evidence in remote branch `origin/backup/friend-implementation` (`commit 7f85892`):

1. **What `commit 7f85892` executed (`results/real_experiment_v2_summary.csv`)**:
   - `100` sampled users × `4` target ranks `(5, 10, 15, 20)` = `400` pairs on the full `943 × 1,682` `u1.base` graph (`80,000` edges), yielding at $m=10$: `LOO = 4.75%`, `CoSRec = 7.25%`, `Score Terms = 4.50%`, `Embedding Similarity = 3.00%`, `GNNExplainer = 3.00%`, `Random = 2.25%`.
   - **Root Cause 1 — Under-trained external checkpoint**: `7f85892:experiments/run_experimentsv2.py` loaded `LightGCN-PyTorch/code/checkpoints/lgn-ml-100k-3-64.pth.tar`. In `7f85892:results/real_experiment_v2.csv`, user `601`'s Rank-5 item (`312`) had `original_score = 2.891`, and Rank-20 targets averaged `original_score = 3.045` across global blockbuster items (`300, 318, 285, 209`). In `LightGCN-PyTorch`, `main.py` overwrites `lgn-ml-100k-3-64.pth.tar` starting from early epochs when embeddings are still collapsed along the global popularity direction. Deleting 10 user edges shrank target scores by `~10.4%` (`score_drop = 0.317`) **and** shrank competing popular items by virtually the same factor, yielding `rank_drop = 0.12` (`0%` exits at Ranks 5, 10, 15 and only `19%` at Rank 20 $\implies 19\% / 4 = 4.75\%$).
   - **Root Cause 2 — Score-Terms absolute-value bug**: `7f85892:experiments/run_experimentsv2.py:46` sorted by `-np.abs(terms)`, ranking strongly *negative* score contributors (whose deletion *raises* $\hat{y}_{ui}$) at the top of the deletion list.
2. **Why converged 1000-epoch LightGCN (`checkpoints/lgn-ml-100k-3-64.pth.tar` on `main`) yields higher exit rates**:
   - At 1000 epochs (`Recall@20 = 0.2775, NDCG@20 = 0.4802`, user `601` Rank-5 score `9.155`), embeddings separate into personalized genre/niche subspaces. Deleting edges supporting item $i$'s niche rotates $e_u$ away from $i$ while leaving user $u$'s other niche candidates strong: standard `Leave-One-Out` at $m=10$ exits **`0.0%` (Rank 1), `4.0%` (Rank 5), `16.0%` (Rank 10), `56.0%` (Rank 15), and `98.0%` (Rank 20)** $\implies (0+4+16+56+98)/5 = \mathbf{34.8\%}$ (`41.2%` with `Beam+Swap`).
3. **Origin of the external `16.1% / 25.3% / 31.2% / 42.4%` table**:
   - Every value in that table is an exact integer multiple of `1 / 510` (`82/510 = 16.1%`, `129/510 = 25.3%`, `216/510 = 42.4%`, `26/510 = 5.1%`) from an external groupmate run (`102 × 5 = 510` cases) outside this repo. Editing `MAX_USERS = 100` in an external script without re-running the script leaves an old Markdown report unchanged on disk. By contrast, all main-table percentages in **this** repository (`main` at `ecaf478`) are exact multiples of `1 / 250 = 0.4%` (`50 × 5` cases) generated directly from `ecaf478` on the full `943 × 1,682` graph.

---

## 8. Technical & Statistical Analysis: LOO vs. CoSRec and Score Terms

Paired two-sided tests over the `250` MovieLens 100K recommendations at $m = 10$:

| Comparison ($m = 10, K = 20$) | Exit@20 (`A` vs `B`) | Discordant Exits (`A:B`) | McNemar Exact $p$ | Mean $\Delta r$ (`A` vs `B`) | Wilcoxon Signed-Rank $p$ |
|---|---:|---:|---:|---:|---:|
| **`Leave-One-Out (Beam+Swap)` vs. `CoSRec`** | **41.2% vs. 33.2%** | `20 : 0` | **$1.91 \times 10^{-6}$** | **+6.12 vs. +4.72** | **$1.10 \times 10^{-19}$** |
| **`Leave-One-Out (Beam+Swap)` vs. `Score Terms`** | **41.2% vs. 37.2%** | `11 : 1` | **$0.00635$** | **+6.12 vs. +5.67** | **$5.95 \times 10^{-6}$** |
| **`Leave-One-Out (Beam+Swap)` vs. `Leave-One-Out`** | **41.2% vs. 34.8%** | `16 : 0` | **$3.05 \times 10^{-5}$** | **+6.12 vs. +5.57** | **$2.48 \times 10^{-7}$** |
| **`Leave-One-Out` vs. `CoSRec`** | **34.8% vs. 33.2%** | `8 : 4` | `0.388` (n.s.) | **+5.57 vs. +4.72** | **$3.98 \times 10^{-10}$** |
| **`Leave-One-Out` vs. `Score Terms`** | 34.8% vs. 37.2% | `0 : 6` | `0.0313` (Eq. 3 > 1-shot) | +5.57 vs. +5.67 | `0.0771` (n.s.) |
| **`Leave-One-Out` vs. `Embedding Similarity`** | **34.8% vs. 23.2%** | `30 : 1` | **$2.98 \times 10^{-8}$** | **+5.57 vs. +2.59** | **$2.90 \times 10^{-29}$** |

- **Why `CoSRec` underperforms discrete LOO search**: `CoSRec` optimizes continuous weights $P \in [0.01, 1]^{|N_u|}$ against a **static** pre-deletion $(K+1)$-th competitor $i_{K+1}$ with strong quadratic proximity damping $2.0\cdot\text{mean}((P-1)^2)$ over 20 SGD steps. Under discrete deletion, a different competitor $c \neq i_{K+1}$ frequently overtakes $i$, and thresholding continuous $P$ introduces a relaxation gap.
- **Nuanced scientific conclusion on Standard `Leave-One-Out` vs. `Score Terms (Eq. 3)`**:
  - At **$m = 1..3$ on ML-100K**, and across **all $m = 1..10$ on sparse Gowalla** (`27.0%` vs `19.0%` at $m=5$; `30.0%` vs `26.0%` at $m=10$), standard one-shot `Leave-One-Out` outperforms `Score Terms (Eq. 3)` because true edge deletion captures degree renormalization and competitor score shifts that Eq. (3) ignores.
  - At **$m = 10$ on dense ML-100K**, standard one-shot `Leave-One-Out` (`34.8%`) falls slightly behind `Score Terms` (`37.2%`) because single edges rarely change integer ranks of top-10 items on dense histories ($\Delta r_j = 0$) and one-shot aggregation ignores joint multi-edge degree rescaling—which **`Leave-One-Out (Beam+Swap)` (`41.2%`, $p = 0.00635$)** directly overcomes.

---

## 9. Evaluation Metrics & Runtime Audit

- **Deletion Success Rate**: `np.mean(new_ranks > k)` (`evaluation/metrics.py:137-140`), where `LightGCN.rank` (`models/lightgcn.py:495-503`) is 1-based over fixed $\mathcal{I}_u$ with strict `>` and ascending item-ID tie-breaking identical to `LightGCN.top_k`.
- **Mean Rank Deterioration**: `np.mean(new_rank - original_rank)` over full candidate list $\mathcal{I}_u$ (untruncated after exiting Top-$K$).
- **Minimal Explanation Size (`m*`)**: Evaluates every prefix $m = 1, 2, \dots, 10$ (`compute_minimal_explanation_size`, `metrics.py:149-188`) and reports:
  1. `Mean m* (exited)` (`3.43` for `Leave-One-Out`, `3.81` for `Beam+Swap`): conditional mean over exited cases only.
  2. `Failure Rate (m=10)` (`63.6%` for `Leave-One-Out`, `58.0%` for `Beam+Swap`): percentage failing within 10 deletions.
  3. `Penalised Mean m*` (`8.24` for `Leave-One-Out`, `7.98` for `Beam+Swap`): assigns `11` (`max_m + 1`) to failed cases for an ungameable all-case average.
- **Runtime Efficiency (`Time / Explanation`)**: Measures explanation ordering generation time per pair (excluding the shared Stage-3 benchmark test). *Reporting note*: On ML-100K and ML-1M, GPU `Beam+Swap` (`1.85 ms` and `3.00 ms`) records its one-off per-graph Krylov matrix-power & kernel warmup (`1.65 s` on ML-100K, `10.97 s` on ML-1M) separately in `experiment_results.json["one_off_setup_sec"]`, whereas `Leave-One-Out` (`6.45 ms`), `Score Terms` (`0.16 ms`), and `Embedding Similarity` (`0.12 ms`) include per-graph setup inside `ms_per_explanation`. State both numbers in the efficiency table caption for full transparency.

---

## 10–12. Stored Results Cross-Check, Statistical Reliability & Extensions Audit

- **Artifact consistency**: `results/RESULTS_REPORT.md`, `results/rq1_rq2_table.csv`, `results/rq3_minimal_size.csv`, and `results/rq4_layer_sweep.csv` match `results/experiment_results.json` to exact rounding precision with zero hardcoded values.
- **Sample sizes & determinism**:
  - ML-100K Main ($K=20$): `50` users (from `937` eligible) × `5` targets = **`250` cases** (`seed=2020`, single seed, no bootstrap CI columns in script).
  - $K$-Sensitivity: `50 × 1 = 50` cases ($K=1$); `30 × 4 = 120` cases ($K \in \{10, 20, 50\}$).
  - SimGCL & RQ4 ($L \in \{1,2,3,4\}$): `30 × 5 = 150` cases per model (`300` epochs).
  - Gowalla & MovieLens 1M: `25 × 4 = 100` cases each.
  - Counterfactual Retraining Check: `5` Rank-15 cases at $m=3$ against an unconfounded `200`-epoch control model (`0.00` frozen $\to$ `+0.80` retrained rank drop, `20%` exit vs `0%` Random). Valid as an illustrative check, but $N=5$ is too small for statistical inference.

---

## 13. Experiment Verdict Table

| Experiment | Implemented? | Actually executed? | Verified? | Safe to report? |
|---|---|---|---|---|
| **MovieLens 100K + LightGCN** | Yes | Yes (`943×1682`, `ep=1000`) | **VERIFIED** | **Yes** |
| **Core baseline comparison** | Yes | Yes (`250` cases, $K=20$) | **VERIFIED** | **Yes** |
| **Minimal explanation size** | Yes | Yes (`m = 1..10`) | **VERIFIED** | **Yes** |
| **Efficiency comparison** | Yes | Yes | **VERIFIED** | **Yes** (note separate 1.65s GPU setup) |
| **K sensitivity (`1, 10, 20, 50`)** | Yes | Yes (`50` / `120` cases) | **VERIFIED** | **Yes** |
| **SimGCL** | Yes | Yes (`ep=300`, `150` cases) | **VERIFIED** | **Yes** (compare with `ep=300` LightGCN `L=3`) |
| **Gowalla** | Yes | Yes (`ep=40`, `100` cases) | **VERIFIED** | **Yes** |
| **MovieLens 1M** | Yes | Yes (`ep=120`, `100` cases) | **VERIFIED** | **Yes** |
| **GNNExplainer** | Yes | Yes (`25` steps, `250` cases) | **VERIFIED** | **Yes** (describe as factual fixed-degree baseline) |
| **Counterfactual retraining check** | Yes | Yes (`5` cases, `200` ep) | **VERIFIED** | **Exploratory only** ($N=5$ sample) |
| **Layer sensitivity (`L=1..4`)** | Yes | Yes (`ep=300`, `150` cases) | **VERIFIED** | **Yes** |

---

## 14. Prioritized Action Plan & FINAL DECISION: Reuse Existing Results or Rerun?

### Classification by Experiment
- **A. READY TO REPORT (No rerun needed)**:
  - `MovieLens 100K + LightGCN (Main K=20)` (`results/rq1_rq2_table.csv`, `results/RESULTS_REPORT.md` §1–3)
  - `Core Baseline Comparison & Minimal Explanation Size m*` (`results/rq3_minimal_size.csv`, `RESULTS_REPORT.md` §3c)
  - `K Sensitivity (K = 1, 10, 20, 50)` (`results/fig_k_sensitivity.pdf`, `RESULTS_REPORT.md` §4)
  - `Gowalla Sparsity Extension` (`RESULTS_REPORT.md` §7, `experiment_results.json["gowalla_extension"]`)
  - `MovieLens 1M Scale Extension` (`RESULTS_REPORT.md` §8, `experiment_results.json["ml1m_extension"]`)
- **B. READY AFTER MINOR DOCUMENTATION NOTES IN PAPER TEXT (No code rerun required)**:
  - `Efficiency Comparison`: State GPU `Beam+Swap` steady-state time (`1.85 ms` ML-100K / `3.00 ms` ML-1M) alongside its one-off per-graph Krylov setup (`1.65 s` / `10.97 s`).
  - `SimGCL` & `RQ4 Layer Sweep`: Note in the paper that both use matched `300`-epoch checkpoints on `30` users (`150` cases), so compare SimGCL directly against `ep=300` LightGCN `L=3`.
  - `GNNExplainer`: Frame explicitly as an optional factual (fixed-degree message-masking) baseline.
- **C. MUST BE RERUN**:
  - **None (`0` experiments have bugs, data leakage, or invalid checkpoints).**
- **D. OPTIONAL EXTENSION**:
  - `Counterfactual Retraining Check`: Keep as a 5-case sanity check, or optionally rerun with `--retrain-cases 20` (~4 min on GPU) if stronger statistical power is desired.

### Explicit Lists
- **Experiments you can keep without rerunning**: **All stored outputs in `results/` (`RESULTS_REPORT.md`, `experiment_results.json`, `rq1_rq2_table.csv`, `rq3_minimal_size.csv`, `rq4_layer_sweep.csv`, and all 5 `.pdf`/`.png` figures).**
- **Experiments you must rerun**: **None.**

### Direct Answers to Final Decision Questions (1–8)
1. **Can I submit the current MovieLens 100K LightGCN baseline comparison as the main result?** **Yes.**
2. **Can I keep the current LOO-versus-CoSRec findings?** **Yes**—report both standard `Leave-One-Out` and `Leave-One-Out (Beam+Swap)` transparently with the paired significance findings in Section 8.
3. **Can I keep the SimGCL and Gowalla results?** **Yes**—both are verified, leak-free, and directly support generality and sparsity claims.
4. **Can I keep GNNExplainer results?** **Yes**, clearly labeled as an optional factual baseline.
5. **Is the 50-user (`250`-case) evaluation sample sufficient, or should I run all 943 users?** Note first that **training ALREADY uses all 943 users**. Evaluating `50` users (`250` paired cases) already yields $p = 1.91\times 10^{-6}$ (`Beam+Swap` vs. `CoSRec`) and $p = 0.00635$ (vs. `Score Terms`). Running `--n-users 943` (`937` eligible users = `4,685` explanations) is optional (~2 min on GPU).
6. **If I optionally rerun at larger evaluation sample size, which exact settings should I use?**  
   `python -m experiments.run_experiment --n-users 943 --targets-per-user 5 --rq4-users 50 --sweep-epochs 300 --retrain-cases 20 --retrain-epochs 200 --include-gowalla --gowalla-epochs 40 --include-ml1m --ml1m-epochs 120`
7. **Can existing valid results be retained while only optional extensions are rerun?** **Yes—100% of current checkpoints and results are valid.**
8. **What is the smallest set of reruns needed to make the paper scientifically defensible?** **Zero reruns.** You can populate the Results section of your paper directly from `results/RESULTS_REPORT.md` and `results/*.pdf` right now.
