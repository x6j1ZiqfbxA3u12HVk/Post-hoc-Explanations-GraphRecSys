# Post-hoc Explanations for Graph-based Recommender Systems

Code, trained models and results for *Explaining the List, Not the Score: Counterfactual
Explanations for Graph-based Recommenders*. The paper refers to release
[`v1.1`](https://github.com/x6j1ZiqfbxA3u12HVk/Post-hoc-Explanations-GraphRecSys/tree/v1.1).

Given a trained graph recommender, a user $u$ and an item $i$ in $u$'s Top-$K$ list, an
explanation method orders the user's past interactions $N_u$. Each ordering is evaluated with an
inference-time deletion test: the first $m$ interactions are removed from the training graph, the
embeddings are propagated again with the layer-0 embeddings fixed (no retraining), and the new
rank of $i$ is measured over the fixed candidate set $\mathcal{I}_u = \mathcal{I} \setminus N_u$.
Node degrees, and therefore the normalised adjacency $D^{-1/2} A D^{-1/2}$, are recomputed after
every deletion.

## Models

- **LightGCN** (He et al., SIGIR 2020): `models/lightgcn.py` (NumPy/SciPy inference and graph
  perturbation) and `models/torch_lightgcn.py` (PyTorch training). Uniform layer weights
  $\alpha_l = 1/(L+1)$, BPR loss with L2 regularisation of the layer-0 embeddings.
- **SimGCL** (Yu et al., SIGIR 2022): `models/simgcl.py`. Inference is identical to LightGCN;
  training adds an InfoNCE loss between two noise-perturbed views.

Default hyperparameters are in `config.py` ($L = 3$, $d = 64$, learning rate $10^{-3}$, L2
weight $10^{-4}$, batch size 2048, seed 2020). The number of epochs is chosen on a validation
split for MovieLens 100K and fixed for Gowalla and MovieLens 1M (see
[Reproducing the paper](#reproducing-the-paper)).

## Datasets

| Dataset | Users | Items | Split | Loader |
|---|---:|---:|---|---|
| MovieLens 100K | 943 | 1,682 | official `u1.base` / `u1.test` | `data/movielens100k.py` |
| Gowalla | 29,858 | 40,981 | split released with LightGCN | `data/gowalla.py` |
| MovieLens 1M | 6,040 | 3,706 | per-user 80/20, seed 2020 | `data/movielens1m.py` |

Every rating is treated as an interaction. MovieLens 100K is included under `data/raw/ml-100k`;
Gowalla and MovieLens 1M are downloaded into `data/raw/` on first use.

## Explanation methods

| Method | Ordering of $N_u$ | Module |
|---|---|---|
| **Beam+Swap** (ours) | beam search over joint removals, judged by the Top-$K$ list; backward pruning if a set is found, one-item swaps if not; greedy fill to 10 items for the evaluation | `explanations/leave_one_out.py`, `explanations/vectorized_search.py` |
| Leave-One-Out (ablation) | rank drop of $i$ after removing each $j$ alone; ties by score drop, then item ID | `explanations/leave_one_out.py` |
| Random | seeded random permutation | `explanations/random_baseline.py` |
| Embedding Similarity | $e_j^\top e_i$ in the final embedding space | `explanations/embedding_similarity.py` |
| Score Terms (Eq. 3) | additive contribution $c_{ui}(j)$ in $\hat{y}_{ui} = \text{own} + \sum_{j \in N_u} c_{ui}(j)$ | `explanations/score_terms.py` |
| CoSRec | learned edge retention weights (Zhang et al., ICONIP 2026) | `explanations/cosrec.py` |
| GNNExplainer | learned edge mask (Ying et al., NeurIPS 2019) | `explanations/gnn_explainer.py` |
| Gradient Saliency | $\partial \hat{y}_{ui} / \partial A_{uj}$ | `explanations/gradient_saliency.py` |

In the code and the result files, Beam+Swap is called `Leave-One-Out (Beam+Swap)` or
`Beam+Swap (full)`. Gradient Saliency is implemented and tested but is not part of the benchmark
tables.

Joint deletions are scored exactly with a low-rank update (`models/lowrank_perturbation.py`).
Removing $S \subseteq N_u$ changes the normalised adjacency only in row $u$ and in the columns of
the removed items, so the change has rank at most $2(|S| + 1)$ and lies in the span of
$\{e_u, A e_u\} \cup \{e_j, A e_j : j \in S\}$. After a per-user precomputation of
$A^s e_x$ for $s \le L$, each $G_{-S}$ is scored without propagating over the full graph, and
the result equals a full rebuild up to floating-point summation order.
`models/gpu_delta_engine.py` applies the same update to batches of users on the GPU and is used
by the batched Beam+Swap search on graphs whose dense item-item matrices fit in device memory.

## Metrics

For explanation sizes $m = 1, \dots, 10$ and list length $K$ (default 20):

- **Top-K Exit Rate**: share of (user, item) pairs with $r_{-S_m}(u, i) > K$.
- **Mean Rank Deterioration**: mean of $r_{-S_m}(u, i) - r_G(u, i)$.
- **Minimal Explanation Size $m^*$**: smallest $m \le 10$ at which the item leaves the Top-K.
- **Failure Rate**: share of pairs that do not leave the Top-K at any $m \le 10$.
- **Time per Explanation**: wall time divided by the number of explanations.

Recommendation accuracy is reported as Recall@20, Precision@20 and NDCG@20 under the all-ranking
protocol.

## Repository layout

```text
config.py               paths and default hyperparameters
check_data.py           validate the MovieLens 100K files and split
dashboard.py            console progress monitor
data/                   dataset loaders
models/                 LightGCN, SimGCL, low-rank deletion scorers
training/train.py       BPR / SimGCL training and epoch selection
explanations/           explanation methods
evaluation/metrics.py   accuracy and deletion-test metrics
experiments/            benchmark drivers and checks
utils/runtime.py        device, thread and status-file utilities
tests/                  pytest suite
checkpoints/            the seven trained models used in the paper
results/                the results reported in the paper
```

## Usage

Python 3.10 or later. A CUDA or ROCm GPU is optional; the benchmark falls back to the CPU.

```bash
pip install -r requirements.txt

python check_data.py      # validate MovieLens 100K
python -m pytest -q       # run the tests
```

## Reproducing the paper

`checkpoints/` and `results/` already hold the models and outputs behind the paper, so each step
below can also be run on its own. `run_experiment` and `export_cases` load a checkpoint if it
exists and train it only if it is missing; the other scripts never train.

1. **Epochs.** On MovieLens 100K, 10% of each user's training ratings are held out, Recall@20 is
   computed on them every 25 epochs (at most 1000), and training stops after four evaluations
   without improvement. Writes `results/epochs/`.

   ```bash
   python -m training.train --select-epochs --model lightgcn --layers 1   # 175 epochs
   python -m training.train --select-epochs --model lightgcn --layers 2   # 300
   python -m training.train --select-epochs --model lightgcn --layers 3   # 500 (main model)
   python -m training.train --select-epochs --model lightgcn --layers 4   # 650
   python -m training.train --select-epochs --model simgcl --layers 3     # 75
   ```

2. **Models and benchmark.** Trains the final models on all training ratings and runs every
   method on MovieLens 100K (LightGCN with $L = 1, \dots, 4$ and SimGCL), Gowalla and
   MovieLens 1M, together with the score-versus-rank analysis and the retraining check. Writes
   `results/experiment_results.json`, `results/RESULTS_REPORT.md` and `results/rq*.csv`.
   `export_cases` then writes one row per case to `results/cases/`. `RESULTS_REPORT.md` is the raw
   output of this run: its list-length and layer tables use $m = 5$, and the list-length table a
   smaller sample, so they differ from the tables in the paper.

   ```bash
   python -m experiments.run_experiment --n-users 100 --main-epochs 500 --simgcl-epochs 75 \
       --layer-epochs 175 300 500 650 --include-gowalla --gowalla-epochs 40 \
       --include-ml1m --ml1m-epochs 120 --retrain-epochs 500 --retrain-cases 10
   python -m experiments.export_cases
   ```

3. **Ablation, confidence intervals and list lengths** for the main model. Writes
   `results/step1/` and `results/step1/k1`, `k10` and `k50`.

   ```bash
   CK=checkpoints/lgn-ml-100k-3-64-ep500.pth.tar
   python -m experiments.run_step1 --stage quality --n-users 100 --checkpoint $CK
   for K in 1 10 50; do
     python -m experiments.run_step1 --stage quality --n-users 100 --top-k $K --checkpoint $CK
   done
   ```

4. **Sensitivity, time and memory**, on the CPU of an otherwise idle machine. Writes
   `results/step1/sensitivity/`, `results/step1/timing.json` and `results/step1/memory.json`.

   ```bash
   export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=-1   # hide the GPU
   python -m experiments.run_sensitivity --checkpoint $CK
   python -m experiments.run_step1 --stage timing --repeats 5 --checkpoint $CK
   python -m experiments.run_step1 --stage memory --checkpoint $CK
   ```

   The times in the paper were measured on an Intel Core i7-7700K with PyTorch 2.6 built with
   Intel MKL. With a PyTorch build without MKL (such as some ROCm builds), CoSRec and
   GNNExplainer run about ten times slower on the CPU.

5. **Checks** cited in the paper. Each writes its results per recommendation.

   ```bash
   python -m experiments.check_search_goal --checkpoint $CK         # same search, other goals
   python -m experiments.check_exhaustive_search --checkpoint $CK   # all sets, up to ten for short histories
   python -m experiments.check_full_history_removal --checkpoint $CK \
       --cases results/step1/cases.csv --out results/full_history_check/cases.csv
   python -m experiments.check_score_margin --checkpoint $CK \
       --cases results/step1/cases.csv --out results/score_margin_check/cases.csv
   python -m experiments.check_cosrec_settings --checkpoint $CK \
       --out results/cosrec_check/authors_settings_k20.csv
   python -m experiments.check_cosrec_settings --checkpoint $CK --top-k 1 --all-users \
       --out results/cosrec_check/authors_settings_k1_all_users.csv
   ```

### Where the numbers in the paper come from

| In the paper | File |
|---|---|
| Main comparison, ablation and exit rate by rank | `results/step1/cases.csv`, `results/step1/quality.json` |
| Score against rank | `results/cases/score_vs_rank_by_rank.json` |
| Time and memory | `results/step1/timing.json`, `results/step1/memory.json` |
| List length $K$ | `results/step1/` and its folders `k1`, `k10` and `k50` |
| SimGCL, Gowalla and MovieLens 1M | `simgcl-ml100k.csv`, `gowalla-lightgcn.csv` and `ml1m-lightgcn.csv` in `results/cases/` |
| Number of layers | `results/cases/layers-L*-ml100k.csv` |
| Sensitivity of Beam+Swap | `results/step1/sensitivity/` |
| Goal of the search, exhaustive search | `results/search_goal_check/`, `results/exhaustive_check/` |
| Whole history removed, score lead | `results/full_history_check/`, `results/score_margin_check/` |
| CoSRec with the settings of its authors | `results/cosrec_check/` |
| Accuracy of the models, retraining check | `results/experiment_results.json` |

Further options of the benchmark driver: `--targets-per-user`, `--rq4-users`, `--cosrec-epochs`,
`--gnn-epochs`, `--skip-simgcl` and `--force-retrain-backbone`
(see `python -m experiments.run_experiment --help`).

## Other tools

To follow a training or benchmark run, start the monitor in a second terminal:

```bash
python dashboard.py           # refreshes until Ctrl+C
python dashboard.py --once    # print one snapshot
```

Generate a human-readable Leave-One-Out explanation for a MovieLens 100K recommendation from the
main LightGCN checkpoint without rerunning the benchmark:

```bash
python -m experiments.demo_loo_explanation --checkpoint checkpoints/lgn-ml-100k-3-64-ep500.pth.tar
```

`--user`, `--item`, `--m` and `--top-k` choose another user, item, explanation size and list
length.
