"""Matrix factorisation for large datasets, trained on stars or on who watched what.

Same alternating method as matrix_factorisation.py, but only the ratings that exist are stored.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse


class SparseMatrixFactorisationRecommender:
    """Learn a short vector for every user and movie with alternating least squares.

    Without rating_weight, the target is the star rating and unrated movies are ignored.

    With rating_weight, the target is 1 for rated movies and 0 for all others. A rated movie counts
    1 + rating_weight * rating and an unrated one counts 1, because we are less sure what a missing
    rating means. This is the method of Hu, Koren and Volinsky (2008), "Collaborative Filtering for
    Implicit Feedback Datasets".
    """

    def __init__(
        self,
        n_factors: int = 20,
        penalty: float = 5.0,
        rating_weight: float | None = None,
        n_rounds: int = 10,
        seed: int = 0,
        n_threads: int = 4,
    ) -> None:
        self.n_factors = n_factors
        self.penalty = penalty
        self.rating_weight = rating_weight
        self.n_rounds = n_rounds
        self.seed = seed
        self.n_threads = n_threads

    def fit(self, train: pd.DataFrame) -> "SparseMatrixFactorisationRecommender":
        users, self._user_ids = pd.factorize(train["userId"], sort=True)
        movies, self._movie_ids = pd.factorize(train["movieId"], sort=True)
        shape = (len(self._user_ids), len(self._movie_ids))
        values = train["rating"].to_numpy(dtype=np.float32)
        self._by_user = sparse.csr_matrix((values, (users, movies)), shape=shape)
        by_movie = self._by_user.T.tocsr()

        rng = np.random.default_rng(self.seed)
        self.Q = rng.normal(0, 0.1, size=(shape[1], self.n_factors)).astype(np.float32)
        for _ in range(self.n_rounds):
            self.P = self._solve_all(self._by_user, self.Q)
            self.Q = self._solve_all(by_movie, self.P)
        return self

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return the k unseen movies with the highest predictions, or none for unknown users."""
        row = np.searchsorted(self._user_ids, user_id)
        if row == len(self._user_ids) or self._user_ids[row] != user_id:
            return []
        seen = self._by_user.indices[self._by_user.indptr[row] : self._by_user.indptr[row + 1]]
        scores = self.Q @ self.P[row]
        scores[seen] = -np.inf
        best = np.argsort(-scores, kind="stable")[: min(k, len(scores) - len(seen))]
        return self._movie_ids[best].tolist()

    def _solve_all(self, ratings: sparse.csr_matrix, fixed: np.ndarray) -> np.ndarray:
        """Return the best vector for every row of ratings while the other side stays fixed."""
        shared = self.penalty * np.eye(self.n_factors, dtype=np.float32)
        if self.rating_weight is not None:
            # Every movie counts at least 1, so that part is the same for all users. Computing it
            # once means that each user only needs a correction for the movies they rated.
            shared += fixed.T @ fixed

        def solve_rows(rows: range) -> np.ndarray:
            left = np.empty((len(rows), self.n_factors, self.n_factors), dtype=np.float32)
            right = np.empty((len(rows), self.n_factors, 1), dtype=np.float32)
            for i, row in enumerate(rows):
                rated = slice(ratings.indptr[row], ratings.indptr[row + 1])
                inputs, stars = fixed[ratings.indices[rated]], ratings.data[rated]
                if self.rating_weight is None:
                    left[i] = shared + inputs.T @ inputs
                    right[i, :, 0] = stars @ inputs
                else:
                    extra = self.rating_weight * stars
                    left[i] = shared + (inputs.T * extra) @ inputs
                    right[i, :, 0] = (1 + extra) @ inputs
            return np.linalg.solve(left, right)[:, :, 0]

        n_rows = ratings.shape[0]
        blocks = [range(start, min(start + 1024, n_rows)) for start in range(0, n_rows, 1024)]
        with ThreadPoolExecutor(self.n_threads) as pool:
            return np.concatenate(list(pool.map(solve_rows, blocks)))
