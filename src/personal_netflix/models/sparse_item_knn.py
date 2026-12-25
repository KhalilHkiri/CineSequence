"""Item kNN for large datasets. Same method as item_knn.py, without the full similarity table."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from personal_netflix.models.item_knn import LIKED_RATING, shrink


class SparseItemKNNRecommender:
    """Compare a block of movies at a time and store only the neighbours that are kept.

    A full table needs movies x movies numbers, about 29 GB for 85,000 movies. Here the memory grows
    with the number of ratings and with movies x n_neighbours.
    """

    def __init__(
        self,
        n_neighbours: int = 20,
        shrinkage: float = 10.0,
        block_size: int = 128,
        n_threads: int = 4,
    ) -> None:
        self.n_neighbours = n_neighbours
        self.shrinkage = shrinkage
        self.block_size = block_size
        self.n_threads = n_threads  # Each one needs memory for its own block.

    def fit(self, train: pd.DataFrame) -> "SparseItemKNNRecommender":
        users, self._user_ids = pd.factorize(train["userId"], sort=True)
        movies, self._movie_ids = pd.factorize(train["movieId"], sort=True)
        values = train["rating"].to_numpy(dtype=np.float32)
        shape = (len(self._user_ids), len(self._movie_ids))
        self._ratings = sparse.csr_matrix((values, (users, movies)), shape=shape)
        self._neighbours = self._find_neighbours()
        return self

    def recommend(self, user_id: int, k: int) -> list[int]:
        """Return up to k unseen movies, or none for a user without liked movies."""
        row = np.searchsorted(self._user_ids, user_id)
        if row == len(self._user_ids) or self._user_ids[row] != user_id:
            return []
        rated = slice(self._ratings.indptr[row], self._ratings.indptr[row + 1])
        seen, ratings = self._ratings.indices[rated], self._ratings.data[rated]

        liked = seen[ratings >= LIKED_RATING]
        scores = np.asarray(self._neighbours[liked].sum(axis=0)).ravel()
        scores[seen] = 0
        best_first = np.argsort(-scores, kind="stable")[:k]
        return self._movie_ids[best_first[scores[best_first] > 0]].tolist()

    def _find_neighbours(self) -> sparse.csr_matrix:
        by_movie = self._ratings.T.tocsr()
        lengths = np.sqrt(np.asarray(by_movie.multiply(by_movie).sum(axis=1)).ravel())
        unit = sparse.diags(1 / lengths, dtype=np.float32) @ by_movie
        rated = by_movie.copy()
        rated.data[:] = 1
        unit_by_user, rated_by_user = unit.T.tocsr(), rated.T.tocsr()

        def neighbours_of_block(start: int) -> sparse.csr_matrix:
            block = slice(start, start + self.block_size)
            similarity = (unit[block] @ unit_by_user).toarray()
            shared_users = (rated[block] @ rated_by_user).toarray()
            similarity = shrink(similarity, shared_users, self.shrinkage)
            rows = np.arange(len(similarity))
            similarity[rows, start + rows] = 0  # A movie is not its own neighbour.
            return self._keep_top(similarity)

        starts = range(0, by_movie.shape[0], self.block_size)
        with ThreadPoolExecutor(self.n_threads) as pool:
            return sparse.vstack(list(pool.map(neighbours_of_block, starts)), format="csr")

    def _keep_top(self, similarity: np.ndarray) -> sparse.csr_matrix:
        n_kept = min(self.n_neighbours, similarity.shape[1])
        columns = np.argpartition(-similarity, n_kept - 1, axis=1)[:, :n_kept]
        rows = np.repeat(np.arange(len(similarity)), n_kept)
        values = np.take_along_axis(similarity, columns, axis=1).ravel()
        kept = sparse.csr_matrix((values, (rows, columns.ravel())), shape=similarity.shape)
        kept.eliminate_zeros()
        return kept
