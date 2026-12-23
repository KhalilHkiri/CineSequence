"""Item kNN: recommend movies similar to the ones the user liked."""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

LIKED_RATING = 4.0


class Recommendation(NamedTuple):
    movie_id: int
    because: list[int]
    """The liked movies that contributed most to the score, strongest first."""


def cosine_similarity(ratings: np.ndarray) -> np.ndarray:
    """Return the cosine similarity between every pair of columns.

    Args:
        ratings: One row per user, one column per movie, 0 where there is no rating.

    Returns:
        A movies x movies matrix. A column of only zeros has similarity 0 with every movie.
    """
    lengths = np.linalg.norm(ratings, axis=0)
    lengths[lengths == 0] = 1  # Zeros divided by 1 stay 0, so nothing is divided by zero.
    unit_columns = ratings / lengths
    return unit_columns.T @ unit_columns


def shrink(similarity: np.ndarray, shared_users: np.ndarray, shrinkage: float) -> np.ndarray:
    """Trust a similarity less when few users rated both movies.

    Multiply each similarity by n / (n + shrinkage), where n is the number of shared users.

    Args:
        similarity: movies x movies matrix.
        shared_users: Matrix of the same shape, holding n for each pair.
        shrinkage: Positive number. Higher means less trust in pairs with few shared users.
    """
    return similarity * shared_users / (shared_users + shrinkage)


def keep_top_neighbours(similarity: np.ndarray, n_neighbours: int) -> np.ndarray:
    """Keep the n_neighbours largest values in each row and set the others to 0.

    Return a new matrix and leave the input unchanged. If a row has no more than n_neighbours
    values, keep them all.
    """
    ranked = np.argsort(similarity, axis=1)
    ranked = ranked[:, 0:-n_neighbours]
    result = np.copy(similarity)
    for i in range(len(ranked)):
        result[i, ranked[i]] = 0
    return result


class ItemKNNRecommender:
    def __init__(self, n_neighbours: int = 20, shrinkage: float = 10.0) -> None:
        self.n_neighbours = n_neighbours
        self.shrinkage = shrinkage

    def fit(self, train: pd.DataFrame) -> "ItemKNNRecommender":
        table = train.pivot(index="userId", columns="movieId", values="rating")
        self._movie_ids = table.columns.to_numpy()
        self._column_of_movie = {movie_id: col for col, movie_id in enumerate(self._movie_ids)}
        self._row_of_user = {user_id: row for row, user_id in enumerate(table.index)}
        self._ratings = table.fillna(0).to_numpy(dtype=np.float32)

        rated = (self._ratings > 0).astype(np.float32)
        shared_users = rated.T @ rated
        similarity = shrink(cosine_similarity(self._ratings), shared_users, self.shrinkage)
        np.fill_diagonal(similarity, 0)  # A movie is not its own neighbour.
        self._neighbours = keep_top_neighbours(similarity, self.n_neighbours)
        return self

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return up to k unseen movies, or none for a user without liked movies."""
        if user_id not in self._row_of_user:
            return []
        ratings = self._ratings[self._row_of_user[user_id]]
        return [recommendation.movie_id for recommendation in self._rank(ratings, k)]

    def recommend_for_ratings(self, ratings: Mapping[int, float], k: int) -> list[Recommendation]:
        """Recommend to someone who was not in the training data. Unknown movies are ignored."""
        vector = np.zeros(len(self._movie_ids), dtype=np.float32)
        for movie_id, rating in ratings.items():
            if movie_id in self._column_of_movie:
                vector[self._column_of_movie[movie_id]] = rating
        return self._rank(vector, k)

    def similar_movies(self, movie_id: int, k: int) -> list[int]:
        """Return up to k neighbours of a movie, most similar first."""
        if movie_id not in self._column_of_movie:
            return []
        return self._best(self._neighbours[self._column_of_movie[movie_id]], k)

    def _rank(self, ratings: np.ndarray, k: int) -> list[Recommendation]:
        liked = np.flatnonzero(ratings >= LIKED_RATING)
        # A movie's score is the sum of its similarities to the movies this user liked.
        contributions = self._neighbours[liked]
        scores = contributions.sum(axis=0)
        scores[ratings > 0] = 0  # Skip movies the user has already rated.

        recommendations = []
        for movie_id in self._best(scores, k):
            shares = contributions[:, self._column_of_movie[movie_id]]
            strongest = [row for row in np.argsort(-shares, kind="stable")[:2] if shares[row] > 0]
            because = self._movie_ids[liked[strongest]].tolist()
            recommendations.append(Recommendation(movie_id, because))
        return recommendations

    def _best(self, scores: np.ndarray, k: int) -> list[int]:
        """Return the ids of the k movies with the highest scores above 0."""
        best_first = np.argsort(-scores, kind="stable")[:k]
        return self._movie_ids[best_first[scores[best_first] > 0]].tolist()
