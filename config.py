"""Shared paths and default hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = ROOT / "data" / "raw"
REPO_DIR = ROOT / "LightGCN-PyTorch"
CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# MovieLens 100K official 80/20 split (u1.base / u1.test)
DEFAULT_FOLD = 1

# LightGCN architecture and training
SEED = 2020
N_LAYERS = 3                  # propagation depth L
EMB_DIM = 64                  # embedding dimension d
INIT_STD = 0.1                # Normal(0, 0.1) initialisation
LEARNING_RATE = 1e-3          # Adam
L2_WEIGHT = 1e-4              # L2 penalty on layer-0 embeddings
BATCH_SIZE = 2048
EPOCHS = 1000
EVAL_EVERY = 50
TEST_BATCH_USERS = 100

# Recommendation list and explanation evaluation
TOP_K = 20
K_SENSITIVITY = (1, 10, 20, 50)  # K=1 corresponds to CoSRec Success@1
EXPLANATION_SIZES = (1, 2, 3, 5, 10)
ALL_EXPLANATION_SIZES = tuple(range(1, 11))
MAX_EXPLANATION_SIZE = 10     # removal budget for m* and failure rate
LAYER_SWEEP = (1, 2, 3, 4)

# SimGCL (Yu et al., SIGIR 2022)
SIMGCL_EPS = 0.1
SIMGCL_CL_RATE = 0.02
SIMGCL_TEMP = 0.2
