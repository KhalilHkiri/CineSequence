"""Turn rating histories into training examples for the transformer. See docs/approach.md."""

from typing import NamedTuple

import numpy as np
import pandas as pd

PADDING = 0  # Means "nothing here", so real movies are numbered from 1.
N_STAR_NUMBERS = 10  # Star numbers count half stars, from 1 (0.5 stars) to 10 (5 stars).
STARS_LIKED = 8  # The star number of 4 stars. From here on, a movie counts as liked.


def input_and_target(history: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Return what the model sees and what it must guess, both with exactly length numbers.

    At every position, the target is the movie that comes right after the input movie. Short
    histories are padded at the front. For long ones, only the latest movies are used.

    Args:
        history: The movie numbers of one user, oldest first.
        length: The number of positions.
    """
    return fit_to_length(history[:-1], length), fit_to_length(history[1:], length)


def fit_to_length(movies: np.ndarray, length: int) -> np.ndarray:
    """Keep the latest movies and pad at the front, so the result has exactly length numbers."""
    latest = movies[-length:]
    fitted = np.full(length, PADDING, dtype=movies.dtype)
    fitted[length - len(latest) :] = latest
    return fitted


def cut_into_pieces(history: np.ndarray, length: int) -> list[np.ndarray]:
    """Cut a long history into pieces of at most length + 1 movies, oldest piece first.

    Every movie except the very first is the target of exactly one piece, so neighbouring pieces
    share one movie. Cutting starts at the end, so only the oldest piece can be shorter.

    Args:
        history: The movie numbers of one user, oldest first.
        length: The number of positions the model has.

    Returns:
        The pieces, ready for input_and_target. Empty if there is nothing to guess.
    """
    pieces = []
    for end in range(len(history), 1, -length):
        start = max(0, end - length - 1)
        pieces.insert(0, history[start:end])
    return pieces


class History(NamedTuple):
    movies: np.ndarray  # The movie numbers of one user, oldest first
    stars: np.ndarray  # The star number this user gave to each of these movies


def user_histories(
    ratings: pd.DataFrame, movie_ids: np.ndarray, seed: int = 0
) -> dict[int, History]:
    """Return the movies of every user and the stars they gave them, oldest first.

    Many ratings of one user have exactly the same time. Their order is unknown, so it is random.
    Sorting them by movie id instead would teach the model a pattern that is not real.

    Args:
        ratings: One row per rating, with userId, movieId, rating and timestamp.
        movie_ids: The known movies, sorted. The first one gets number 1. Others are left out.
        seed: Makes the random order reproducible.
    """
    known = ratings["movieId"].isin(movie_ids).to_numpy()
    users, movies, ratings_given, times = (
        ratings[column].to_numpy()[known] for column in ("userId", "movieId", "rating", "timestamp")
    )
    tie_breaker = np.random.default_rng(seed).random(len(users), dtype=np.float32)
    order = np.lexsort((tie_breaker, times, users))
    numbers = (np.searchsorted(movie_ids, movies[order]) + 1).astype(np.int32)
    stars = np.rint(ratings_given[order] * 2).astype(np.int32)
    user_ids, starts = np.unique(users[order], return_index=True)
    histories = map(History, np.split(numbers, starts[1:]), np.split(stars, starts[1:]))
    return dict(zip(user_ids.tolist(), histories, strict=True))


class TrainingExamples(NamedTuple):
    inputs: np.ndarray  # The movies the model sees, with shape (pieces, length)
    stars: np.ndarray  # The star numbers of these movies, with shape (pieces, length)
    targets: np.ndarray  # What it must guess, with shape (pieces, length)
    movie_ids: np.ndarray  # The MovieLens id of movie number i is movie_ids[i - 1]


def training_examples(
    ratings: pd.DataFrame, length: int, only_liked: bool = False
) -> TrainingExamples:
    """Turn a table of ratings into everything the transformer needs for training.

    Args:
        ratings: One row per rating, with userId, movieId, rating and timestamp.
        length: The number of positions the model has.
        only_liked: Replace the targets with less than 4 stars by padding, so they do not count.
    """
    movie_ids = np.unique(ratings["movieId"].to_numpy())
    pieces = [
        History(*piece)
        for movies, stars in user_histories(ratings, movie_ids).values()
        for piece in zip(
            cut_into_pieces(movies, length), cut_into_pieces(stars, length), strict=True
        )
    ]
    inputs = np.empty((len(pieces), length), dtype=np.int32)
    stars = np.empty((len(pieces), length), dtype=np.int32)
    target_stars = np.empty((len(pieces), length), dtype=np.int32)
    targets = np.empty((len(pieces), length), dtype=np.int32)
    for i, piece in enumerate(pieces):
        inputs[i], targets[i] = input_and_target(piece.movies, length)
        # The model never sees the stars of the targets. They only decide which targets count.
        stars[i], target_stars[i] = input_and_target(piece.stars, length)
    if only_liked:
        targets[target_stars < STARS_LIKED] = PADDING
    return TrainingExamples(inputs, stars, targets, movie_ids)
