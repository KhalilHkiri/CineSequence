"""Load the ratings of a MovieLens dataset."""

from pathlib import Path

import pandas as pd

# Half the size of the default types: 0.5 GB instead of 1 GB for the 32 million ratings of ml-32m.
TYPES = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int32"}


def load_ratings(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "ratings.csv", dtype=TYPES)
