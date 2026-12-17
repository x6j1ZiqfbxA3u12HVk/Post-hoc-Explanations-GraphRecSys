"""Validate the MovieLens 100K files and print basic statistics."""
from data.movielens100k import (
    load_movielens_full,
    load_movielens_split,
    load_movie_titles,
)


def main():
    df = load_movielens_full()
    train, test = load_movielens_split(fold=1)
    titles = load_movie_titles()

    print("\nMovieLens 100K loaded successfully")
    print(f"All ratings:        {len(df)}")
    print(f"Users:              {df['user_id'].nunique()}")
    print(f"Items:              {df['item_id'].nunique()}")
    print(f"Train / test edges: {len(train)} / {len(test)}")
    print(f"Density (full):     {len(df) / (943 * 1682):.3f}")

    print("\nFirst five rows:")
    print(df.head())
    print("\nExample titles:")
    print(titles.head(3))


if __name__ == "__main__":
    main()
