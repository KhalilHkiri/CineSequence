"""Matrix factorisation with alternating least squares. See docs/approach.md for the maths."""

import numpy as np
import pandas as pd


def solve_vector(inputs: np.ndarray, ratings: np.ndarray, penalty: float) -> np.ndarray:
    """Return the vector that minimises the ridge regression loss for one user or one movie.

    Args:
        inputs: The fixed vectors, one per row (X in the notes).
        ratings: The rating that belongs to each row (r in the notes).
        penalty: How strongly large values are punished (lambda in the notes).
    """
    n_factors = inputs.shape[1]
    return np.linalg.solve(inputs.T @ inputs + penalty * np.eye(n_factors), inputs.T @ ratings)


class MatrixFactorisationRecommender:
    def __init__(
        self,
        n_factors: int = 20,
        user_penalty: float = 5.0,
        movie_penalty: float = 5.0,
        n_rounds: int = 10,
        seed: int = 0,
    ) -> None:
        self.P = None
        self.Q = None
        self.n_factors = n_factors
        self.user_penalty = user_penalty
        self.movie_penalty = movie_penalty
        self.n_rounds = n_rounds
        self.seed = seed
        self.ratings = None

    def fit(self, train: pd.DataFrame) -> "MatrixFactorisationRecommender":
        self.ratings = train.pivot(index="userId", columns="movieId", values="rating")
        R = self.ratings.to_numpy(dtype=float)
        observed = ~np.isnan(R)
        n_users, n_movies = R.shape

        rng = np.random.default_rng(self.seed)
        self.P = np.zeros((n_users, self.n_factors))  # overwritten in round 1
        self.Q = rng.normal(0, 0.1, size=(n_movies, self.n_factors))

        for _ in range(self.n_rounds):
            for i in range(n_users):
                seen = np.flatnonzero(observed[i])
                self.P[i] = solve_vector(self.Q[seen], R[i, seen], self.user_penalty)
            for j in range(n_movies):
                raters = np.flatnonzero(observed[:, j])
                self.Q[j] = solve_vector(self.P[raters], R[raters, j], self.movie_penalty)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Return the predicted rating for a user and a movie from the training data."""
        userId_pos = self.ratings.index.get_loc(user_id)
        movieId_pos = self.ratings.columns.get_loc(movie_id)
        return self.P[userId_pos] @ self.Q[movieId_pos]

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return the k unseen movies with the highest predictions, or none for unknown users."""
        if user_id not in self.ratings.index:
            return []

        i = self.ratings.index.get_loc(user_id)
        unseen = np.flatnonzero(self.ratings.iloc[i].isna())
        scores = self.Q[unseen] @ self.P[i]
        best = np.argsort(-scores)[:k]
        return self.ratings.columns[unseen[best]].tolist()
