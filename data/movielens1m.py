"""MovieLens 1M loader.

6,040 users, 3,706 rated movies and 1,000,209 ratings. User and item IDs are remapped to
contiguous 0-based indices, and each user's ratings are split 80/20 with a fixed seed.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import ssl
import tempfile
import urllib.request
import zipfile

import certifi
import numpy as np
import pandas as pd

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_movielens_1m(data_dir: Path = Path("data/raw")) -> Path:
    """Download and extract MovieLens 1M if not already present."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "ml-1m"
    required = ("ratings.dat", "movies.dat")
    if all((dataset_dir / f).exists() for f in required):
        return dataset_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())

    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "ml-1m.zip"
        with urllib.request.urlopen(ML_1M_URL, context=context, timeout=90) as resp:
            zip_path.write_bytes(resp.read())
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(tmp_path)

        extracted = tmp_path / "ml-1m"
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        shutil.move(str(extracted), str(dataset_dir))

    return dataset_dir


def load_movielens_1m_split(
    data_dir: Path = Path("data/raw"),
    test_ratio: float = 0.2,
    seed: int = 2020,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], dict[str, object]]:
    """Load MovieLens 1M with contiguous 0-based IDs, film titles, and per-user 80/20 split."""
    dataset_dir = download_movielens_1m(data_dir)

    movies = pd.read_csv(
        dataset_dir / "movies.dat",
        sep="::",
        engine="python",
        header=None,
        encoding="latin-1",
        names=["raw_item_id", "title", "genres"],
    )
    ratings = pd.read_csv(
        dataset_dir / "ratings.dat",
        sep="::",
        engine="python",
        header=None,
        encoding="latin-1",
        names=["raw_user_id", "raw_item_id", "rating", "timestamp"],
    )

    unique_users = np.sort(ratings["raw_user_id"].unique())
    unique_items = np.sort(ratings["raw_item_id"].unique())
    user_map = {int(raw): idx for idx, raw in enumerate(unique_users)}
    item_map = {int(raw): idx for idx, raw in enumerate(unique_items)}

    ratings["user_id"] = ratings["raw_user_id"].map(user_map).astype(np.int64)
    ratings["item_id"] = ratings["raw_item_id"].map(item_map).astype(np.int64)
    titles = {
        item_map[int(r)]: str(t)
        for r, t in zip(movies["raw_item_id"], movies["title"])
        if int(r) in item_map
    }

    # Every ML-1M user has >= 20 ratings, so each keeps >= 16 training edges.
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(ratings), dtype=bool)
    for _, group in ratings.groupby("user_id", sort=True):
        idx = group.index.to_numpy()
        n_test = max(1, int(round(len(idx) * test_ratio)))
        chosen = rng.choice(idx, size=n_test, replace=False)
        is_test[chosen] = True

    train_df = ratings.loc[~is_test, ["user_id", "item_id", "rating", "timestamp"]].reset_index(drop=True)
    test_df = ratings.loc[is_test, ["user_id", "item_id", "rating", "timestamp"]].reset_index(drop=True)

    n_users = len(unique_users)
    n_items = len(unique_items)
    stats: dict[str, object] = {
        "dataset": "MovieLens 1M",
        "n_users": int(n_users),
        "n_items": int(n_items),
        "train_edges": int(len(train_df)),
        "test_edges": int(len(test_df)),
        "density": float(len(ratings) / float(n_users * n_items)),
    }
    print(f"[ml-1m] loaded: {stats}")
    return train_df, test_df, titles, stats
