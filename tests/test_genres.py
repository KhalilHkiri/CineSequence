import numpy as np
import pandas as pd

from cinesequence.data.genres import load_genres

MOVIES = pd.DataFrame(
    {
        "movieId": [10, 20, 30, 40],
        "genres": ["Animation|Comedy", "Horror", "(no genres listed)", "Western"],
    }
)


def test_one_row_per_movie_number():
    genres = load_genres(MOVIES, np.array([10, 20, 30]))
    assert genres.names == ["Animation", "Comedy", "Horror"]  # Movie 40 is not asked for
    assert genres.table.tolist() == [[0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]]
    assert genres.table.dtype == np.float32


def test_rows_follow_the_movie_numbers_and_unknown_movies_are_empty():
    genres = load_genres(MOVIES, np.array([20, 99, 10]))
    assert genres.table.tolist() == [[0, 0, 0], [0, 0, 1], [0, 0, 0], [1, 1, 0]]
