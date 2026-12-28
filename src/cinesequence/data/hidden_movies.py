"""Turn the liked movies of a user into questions for the two-tower model. See docs/approach.md."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from cinesequence.data.sequences import STARS_LIKED, fit_to_length, user_histories


def hide_one_movie(
    liked: np.ndarray, length: int, random: np.random.Generator
) -> tuple[np.ndarray, int]:
    """Hide one random movie and return the others, which the model may see.

    Args:
        liked: The numbers of the movies one user liked, at least two, without repeats.
        length: How many movies the model sees at most. If there are more, a random selection.
        random: Makes the random choices, so that they are reproducible.

    Returns:
        The movies the model sees, with exactly length numbers (0 is padding), and the hidden one.
    """
    liked_copy = random.permutation(liked)
    random_index = random.integers(0, len(liked_copy), 1)
    hidden_movie = liked_copy[random_index]
    return (fit_to_length(np.delete(liked_copy, random_index), length), hidden_movie[0])


def liked_movies(ratings: pd.DataFrame, movie_ids: np.ndarray) -> dict[int, np.ndarray]:
    """Return the numbers of the movies that every user gave at least 4 stars.

    Args:
        ratings: One row per rating, with userId, movieId, rating and timestamp.
        movie_ids: The known movies, sorted. The first one gets number 1. Others are left out.
    """
    histories = user_histories(ratings, movie_ids)
    return {
        user: history.movies[history.stars >= STARS_LIKED] for user, history in histories.items()
    }


def hidden_chances(liked: list[np.ndarray], n_movies: int) -> np.ndarray:
    """Return how likely every movie number is to be the hidden one of a random user.

    A user hides each of their liked movies equally often, so with 4 liked movies, each one has a
    chance of 1/4. The result is the average over all users with at least two liked movies.

    Args:
        liked: The numbers of the liked movies of each user.
        n_movies: The number of real movies.

    Returns:
        One chance per movie number, with shape (n_movies + 1). Number 0 is padding.
    """
    enough = [movies for movies in liked if len(movies) >= 2]
    sizes = np.array([len(movies) for movies in enough])
    shares = np.repeat(1 / sizes, sizes)
    return np.bincount(np.concatenate(enough), shares, minlength=n_movies + 1) / len(enough)


def batches(
    liked: list[np.ndarray], batch_size: int, length: int, random: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Ask every user one question, in random order. This is one epoch.

    Users who liked fewer than two movies are left out: after hiding one, nothing would be left.

    Args:
        liked: The numbers of the liked movies of each user.
        batch_size: How many users to put into one batch. The last one may be smaller.
        length: How many movies of each user the model sees at most.
        random: Makes the random choices, so that they are reproducible.

    Yields:
        The movies the model sees, with shape (users, length), and the hidden ones, with shape
        (users).
    """
    enough = [movies for movies in liked if len(movies) >= 2]
    order = random.permutation(len(enough))
    for start in range(0, len(order), batch_size):
        questions = [
            hide_one_movie(enough[user], length, random)
            for user in order[start : start + batch_size]
        ]
        seen, hidden = zip(*questions, strict=True)
        yield np.stack(seen), np.array(hidden)
