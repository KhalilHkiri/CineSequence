import numpy as np
import pandas as pd
import pytest

from personal_netflix.models.matrix_factorisation import MatrixFactorisationRecommender
from personal_netflix.models.sparse_matrix_factorisation import (
    SparseMatrixFactorisationRecommender,
)


@pytest.fixture
def ratings() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pairs = np.argwhere(rng.random((50, 30)) < 0.3)
    # Ids with gaps, so that an id cannot be mistaken for a row number.
    table = pd.DataFrame({"userId": pairs[:, 0] * 3 + 5, "movieId": pairs[:, 1] * 7 + 2})
    table["rating"] = rng.integers(1, 11, len(table)) / 2
    return table.sample(frac=1, random_state=0)


def test_star_version_matches_the_simple_version(ratings):
    simple = MatrixFactorisationRecommender(4, 2.0, 2.0, n_rounds=5).fit(ratings)
    scalable = SparseMatrixFactorisationRecommender(4, 2.0, n_rounds=5).fit(ratings)
    np.testing.assert_allclose(scalable.P @ scalable.Q.T, simple.P @ simple.Q.T, atol=1e-3)
    for user_id in ratings["userId"].unique():
        assert scalable.recommend(user_id, 5) == simple.recommend(user_id, 5)


def test_watched_version_solves_the_weighted_problem_over_all_movies(ratings):
    model = SparseMatrixFactorisationRecommender(3, 2.0, rating_weight=0.5, n_rounds=2).fit(ratings)
    stars = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0).to_numpy()
    # The movie vectors were solved last, so each must be the exact solution for the final P.
    for column, solution in enumerate(model.Q):
        target, weights = stars[:, column] > 0, 1 + 0.5 * stars[:, column]
        left = model.P.T @ np.diag(weights) @ model.P + 2.0 * np.eye(3)
        expected = np.linalg.solve(left, model.P.T @ (weights * target))
        np.testing.assert_allclose(solution, expected, atol=1e-4)


def test_watched_version_recommends_what_similar_users_watched():
    likes = {1: [10, 20, 30], 2: [10, 20, 30], 3: [40, 50], 4: [40, 50], 5: [10, 20]}
    rows = [(user, movie, 5.0) for user, movies in likes.items() for movie in movies]
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating"])
    model = SparseMatrixFactorisationRecommender(2, 0.1, rating_weight=1.0).fit(train)
    assert model.recommend(user_id=5, k=1) == [30]
    assert sorted(model.recommend(user_id=5, k=10)) == [30, 40, 50]
    assert model.recommend(user_id=99, k=3) == []
