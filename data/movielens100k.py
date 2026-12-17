"""MovieLens 100K loader.

    download_movielens(data_dir)          -> dataset folder
    load_movielens_full(data_dir)         -> all 100,000 ratings
    load_movielens_split(data_dir, fold)  -> validated train, test (0-based ids)
    load_movie_titles(data_dir)           -> Series item_id -> title
    prepare_for_lightgcn(repo_dir, ...)   -> train.txt/test.txt for LightGCN-PyTorch

Every rating (1-5 stars) is an edge. IDs are shifted to 0-based in `read_ratings`
and nowhere else.
"""
from pathlib import Path
import shutil
import ssl
import tempfile
import urllib.request
import zipfile

import certifi
import pandas as pd

ML_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
N_USERS, N_ITEMS, N_RATINGS = 943, 1682, 100_000
REQUIRED = ["u.data", "u.item"] + [
    f"u{k}.{s}" for k in range(1, 6) for s in ("base", "test")
]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def download_movielens(data_dir: Path = Path("data/raw")) -> Path:
    """Download and extract MovieLens 100K if necessary (interruption-safe)."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "ml-100k"

    if all((dataset_dir / f).exists() for f in REQUIRED):
        return dataset_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())

    # Work in a temp folder so an interrupted run never leaves a half-extracted dataset.
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        tmp = Path(tmp)
        zip_path = tmp / "ml-100k.zip"
        with urllib.request.urlopen(ML_100K_URL, context=context, timeout=60) as response:
            zip_path.write_bytes(response.read())
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(tmp)

        extracted = tmp / "ml-100k"
        missing = [f for f in REQUIRED if not (extracted / f).exists()]
        _check(not missing, f"Downloaded archive is missing files: {missing}")

        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        shutil.move(str(extracted), str(dataset_dir))

    return dataset_dir


def read_ratings(path: Path) -> pd.DataFrame:
    """Read ratings and convert IDs from 1-based to 0-based."""
    df = pd.read_csv(path, sep="\t", names=COLUMNS)
    df["user_id"] -= 1
    df["item_id"] -= 1
    return df


def load_movielens_full(data_dir: Path = Path("data/raw")) -> pd.DataFrame:
    """All 100,000 ratings, checked against the published dataset statistics."""
    df = read_ratings(download_movielens(data_dir) / "u.data")
    _check(len(df) == N_RATINGS, f"Expected {N_RATINGS} ratings, got {len(df)}")
    _check(df.user_id.nunique() == N_USERS, "Wrong number of users")
    _check(df.item_id.nunique() == N_ITEMS, "Wrong number of items")
    _check(not df.duplicated(["user_id", "item_id"]).any(), "Duplicate pairs")
    _check(df[COLUMNS].notna().all().all(), "Missing values")
    return df


def validate_split(full: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Raise ValueError if the split is not clean. Returns summary statistics."""
    for name, df in (("train", train), ("test", test)):
        _check(df.user_id.between(0, N_USERS - 1).all(), f"{name}: user id out of range")
        _check(df.item_id.between(0, N_ITEMS - 1).all(), f"{name}: item id out of range")
        _check(not df.duplicated(["user_id", "item_id"]).any(), f"{name}: duplicate pairs")
        _check(df[COLUMNS].notna().all().all(), f"{name}: missing values")

    pairs = lambda d: set(zip(d.user_id, d.item_id))
    p_train, p_test, p_full = pairs(train), pairs(test), pairs(full)
    _check(not (p_train & p_test), "LEAKAGE: pairs appear in both train and test")
    _check(p_train | p_test == p_full, "train + test does not equal the full dataset")
    _check(len(test) == N_RATINGS // 5, f"Test size {len(test)} is not 20%")

    train_deg = train.groupby("user_id").size()
    _check(len(train_deg) == N_USERS, "Some users have no training edges")

    return {
        "train_edges": len(train),
        "test_edges": len(test),
        "min_train_degree": int(train_deg.min()),
        "median_train_degree": float(train_deg.median()),
        "users_without_test_items": N_USERS - test.user_id.nunique(),
        "items_without_train_edges": N_ITEMS - train.item_id.nunique(),
    }


def load_movielens_split(data_dir: Path = Path("data/raw"), fold: int = 1):
    """Load an official MovieLens train/test split. Raises if it is not clean."""
    if fold not in range(1, 6):
        raise ValueError("Fold must be between 1 and 5.")

    dataset_dir = download_movielens(data_dir)
    train = read_ratings(dataset_dir / f"u{fold}.base")
    test = read_ratings(dataset_dir / f"u{fold}.test")

    stats = validate_split(load_movielens_full(data_dir), train, test)
    print(f"[split] fold {fold} validated: {stats}")
    return train, test


def load_movie_titles(data_dir: Path = Path("data/raw")) -> pd.Series:
    """Load movie titles indexed by 0-based item ID."""
    dataset_dir = download_movielens(data_dir)
    movies = pd.read_csv(
        dataset_dir / "u.item",
        sep="|",
        header=None,
        encoding="latin-1",
        usecols=[0, 1],
        names=["item_id", "title"],
    )
    movies["item_id"] -= 1
    _check(len(movies) == N_ITEMS, "Wrong number of films in u.item")
    return movies.set_index("item_id")["title"]


# Export to the input format of LightGCN-PyTorch (commit 947ca2b).
def write_repo_format(df: pd.DataFrame, path: Path) -> None:
    """One line per user: 'user item item ...'. No blank lines (the repo's
    loader crashes on them)."""
    lines = [
        f"{int(u)} " + " ".join(str(int(i)) for i in sorted(items))
        for u, items in df.groupby("user_id").item_id
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if new in text:
        return  # already patched
    _check(old in text, f"Expected line not found in {path}; wrong repo commit?")
    path.write_text(text.replace(old, new, 1))


def patch_repo(repo_dir: Path) -> None:
    """Register 'ml-100k' as a dataset name in the official repo."""
    _replace_once(
        repo_dir / "code" / "world.py",
        "all_dataset = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book']",
        "all_dataset = ['lastfm', 'gowalla', 'yelp2018', 'amazon-book', 'ml-100k']",
    )
    _replace_once(
        repo_dir / "code" / "register.py",
        "if world.dataset in ['gowalla', 'yelp2018', 'amazon-book']:",
        "if world.dataset in ['gowalla', 'yelp2018', 'amazon-book', 'ml-100k']:",
    )


def prepare_for_lightgcn(
    repo_dir,
    data_dir: Path = Path("data/raw"),
    fold: int = 1,
    patch: bool = True,
) -> Path:
    """Write train.txt/test.txt into <repo>/data/ml-100k and patch the repo."""
    repo_dir = Path(repo_dir)
    _check((repo_dir / "code" / "world.py").exists(), f"{repo_dir} is not the LightGCN repo")

    train, test = load_movielens_split(data_dir, fold)
    out = repo_dir / "data" / "ml-100k"
    out.mkdir(parents=True, exist_ok=True)
    write_repo_format(train, out / "train.txt")
    write_repo_format(test, out / "test.txt")
    (out / "split_info.txt").write_text(
        f"MovieLens 100K, official split u{fold}.base / u{fold}.test\n"
        f"Source: {ML_100K_URL}\n"
        "Every rating (1-5 stars) is an edge, in train and test. Ids are 0-based.\n"
        f"Train edges: {len(train)}, test edges: {len(test)}.\n"
    )
    if patch:
        patch_repo(repo_dir)
    print(f"[done] {out}")
    print('[run]  cd code && python main.py --decay=1e-4 --lr=0.001 --layer=3 '
          '--seed=2020 --dataset="ml-100k" --topks="[20]" --recdim=64')
    return out


if __name__ == "__main__":
    import sys
    prepare_for_lightgcn(sys.argv[1] if len(sys.argv) > 1 else "LightGCN-PyTorch")
