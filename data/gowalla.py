"""Gowalla loader using the split published with LightGCN-PyTorch (commit 947ca2b).

29,858 users, 40,981 items, 810,128 training and 217,242 test interactions
(density 0.00084, against 0.063 for MovieLens 100K).
"""
from __future__ import annotations

from pathlib import Path
import shutil
import ssl
import tempfile
import urllib.request

import certifi
import numpy as np
import pandas as pd

GOWALLA_COMMIT = "947ca2b3b1d2d3545b114145710cb06c4e57b3d2"
GOWALLA_BASE_URL = (
    f"https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/{GOWALLA_COMMIT}/data/gowalla"
)
GOWALLA_N_USERS = 29_858
GOWALLA_N_ITEMS = 40_981


def download_gowalla(data_dir: Path = Path("data/raw")) -> Path:
    """Download Gowalla `train.txt` and `test.txt` unless already present."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "gowalla"
    required = ("train.txt", "test.txt")
    if all((dataset_dir / f).exists() for f in required):
        return dataset_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())

    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        tmp_dir = Path(tmp) / "gowalla"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for fname in required:
            url = f"{GOWALLA_BASE_URL}/{fname}"
            with urllib.request.urlopen(url, context=context, timeout=90) as resp:
                (tmp_dir / fname).write_bytes(resp.read())

        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        shutil.move(str(tmp_dir), str(dataset_dir))

    return dataset_dir


def _parse_lightgcn_adjlist(path: Path) -> pd.DataFrame:
    users: list[int] = []
    items: list[int] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for raw_line in f:
            parts = raw_line.strip().split()
            if len(parts) <= 1:
                continue
            u = int(parts[0])
            for item_str in parts[1:]:
                users.append(u)
                items.append(int(item_str))
    return pd.DataFrame(
        {
            "user_id": np.asarray(users, dtype=np.int64),
            "item_id": np.asarray(items, dtype=np.int64),
        }
    )


def load_gowalla_split(data_dir: Path = Path("data/raw")) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load the Gowalla train/test split (0-based IDs) and summary statistics."""
    dataset_dir = download_gowalla(data_dir)
    train_df = _parse_lightgcn_adjlist(dataset_dir / "train.txt")
    test_df = _parse_lightgcn_adjlist(dataset_dir / "test.txt")

    n_users = int(max(train_df["user_id"].max(), test_df["user_id"].max()) + 1)
    n_items = int(max(train_df["item_id"].max(), test_df["item_id"].max()) + 1)
    total_edges = len(train_df) + len(test_df)
    density = total_edges / float(n_users * n_items)

    stats: dict[str, object] = {
        "dataset": "Gowalla",
        "n_users": n_users,
        "n_items": n_items,
        "train_edges": int(len(train_df)),
        "test_edges": int(len(test_df)),
        "density": float(density),
    }
    print(f"[gowalla] loaded: {stats}")
    return train_df, test_df, stats
