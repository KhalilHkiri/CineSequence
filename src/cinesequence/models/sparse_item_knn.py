"""Item kNN for large datasets. Same method as item_knn.py, without the full similarity table."""

import io
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from cinesequence.models.item_knn import LIKED_RATING, Recommendation, shrink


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

        return [recommendation.movie_id for recommendation in self._rank(seen, ratings, k)]

    def recommend_for_ratings(self, ratings: Mapping[int, float], k: int) -> list[Recommendation]:
        """Recommend to someone who was not in the training data. Unknown movies are ignored."""
        known = {movie: rating for movie, rating in ratings.items() if self._knows(movie)}
        seen = np.searchsorted(self._movie_ids, np.array(sorted(known), dtype=np.int64))
        return self._rank(seen, np.array([known[movie] for movie in sorted(known)]), k)

    def similar_movies(self, movie_id: int, k: int) -> list[int]:
        """Return up to k neighbours of a movie, most similar first."""
        if not self._knows(movie_id):
            return []
        column = np.searchsorted(self._movie_ids, movie_id)
        return self._movie_ids[self._best(self._neighbours[[column]].toarray()[0], k)].tolist()

    def to_bytes(self) -> bytes:
        """Return what is needed to recommend to visitors, without anyone's ratings."""
        file = io.BytesIO()
        table = self._neighbours
        np.savez_compressed(
            file,
            movie_ids=self._movie_ids,
            data=table.data,
            indices=table.indices,
            indptr=table.indptr,
        )
        return file.getvalue()

    @classmethod
    def from_bytes(cls, artifact: bytes) -> "SparseItemKNNRecommender":
        """Restore a model for recommend_for_ratings and similar_movies."""
        with np.load(io.BytesIO(artifact), allow_pickle=False) as saved:
            model = cls()
            model._movie_ids = saved["movie_ids"]
            size = len(model._movie_ids)
            model._neighbours = sparse.csr_matrix(
                (saved["data"], saved["indices"], saved["indptr"]), shape=(size, size)
            )
        return model

    def _knows(self, movie_id: int) -> bool:
        column = np.searchsorted(self._movie_ids, movie_id)
        return column < len(self._movie_ids) and self._movie_ids[column] == movie_id

    def _rank(self, seen: np.ndarray, ratings: np.ndarray, k: int) -> list[Recommendation]:
        liked = seen[ratings >= LIKED_RATING]
        contributions = self._neighbours[liked]
        scores = np.asarray(contributions.sum(axis=0)).ravel()
        scores[seen] = 0  # Skip movies the user has already rated.
        best = self._best(scores, k)

        shares = contributions[:, best].toarray()
        recommendations = []
        for i, column in enumerate(best):
            strongest = np.argsort(-shares[:, i], kind="stable")[:2]
            because = liked[strongest[shares[strongest, i] > 0]]
            recommendations.append(
                Recommendation(int(self._movie_ids[column]), self._movie_ids[because].tolist())
            )
        return recommendations

    def _best(self, scores: np.ndarray, k: int) -> np.ndarray:
        """Return the columns of the k highest scores above 0."""
        best_first = np.argsort(-scores, kind="stable")[:k]
        return best_first[scores[best_first] > 0]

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
