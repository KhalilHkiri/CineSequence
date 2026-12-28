"""Turn the genres of the movies into numbers that a neural network can read."""

from typing import NamedTuple

import numpy as np
import pandas as pd

NO_GENRES = "(no genres listed)"  # What MovieLens writes when it knows no genre


class Genres(NamedTuple):
    names: list[str]  # The name of each column, in alphabetical order
    table: np.ndarray  # 1 where the movie has the genre, else 0. Row i belongs to movie number i


def load_genres(movies: pd.DataFrame, movie_ids: np.ndarray) -> Genres:
    """Return a table with one row per movie number and one column per genre.

    Row 0 belongs to padding and is empty, like the rows of movies without genres.

    Args:
        movies: The table movies.csv, with movieId and genres such as "Animation|Comedy".
        movie_ids: The MovieLens ids. The movie movie_ids[i - 1] has number i.
    """
    genres = movies.set_index("movieId")["genres"].reindex(movie_ids).replace(NO_GENRES, "")
    dummies = genres.fillna("").str.get_dummies("|")
    padding = np.zeros((1, dummies.shape[1]), dtype=np.float32)
    return Genres(list(dummies.columns), np.vstack([padding, dummies.to_numpy(np.float32)]))
