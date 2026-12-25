import numpy as np
import pandas as pd
import pytest

from personal_netflix.models.matrix_factorisation import (
    MatrixFactorisationRecommender,
    solve_vector,
)


def ratings_table(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


USERS = range(10, 30)

# Lina is 1 and Ben is 2. Two factors can reproduce these ratings.
LINA_AND_BEN = ratings_table(
    [(1, 10, 5.0), (1, 20, 1.0), (1, 30, 3.0), (2, 10, 1.0), (2, 20, 4.0), (2, 30, 2.5)]
)


def test_solve_vector_gives_linas_vector_from_the_notes():
    inputs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    result = solve_vector(inputs, np.array([5.0, 1.0, 4.0]), penalty=1)
    np.testing.assert_allclose(result, [2.75, 0.75])


def test_solve_vector_works_with_fewer_ratings_than_factors():
    result = solve_vector(np.array([[1.0, 0.0]]), np.array([5.0]), penalty=1)
    np.testing.assert_allclose(result, [2.5, 0], atol=1e-12)


def test_predictions_reproduce_the_training_ratings():
    model = MatrixFactorisationRecommender(2, 0.001, 0.001, n_rounds=50).fit(LINA_AND_BEN)
    for row in LINA_AND_BEN.itertuples():
        assert model.predict(row.userId, row.movieId) == pytest.approx(row.rating, abs=0.05)


def test_a_missing_rating_is_predicted_and_not_treated_as_zero():
    # Everyone rates movies 20 and 40 twice as high as 10 and 30. User 3 has not rated movie 20.
    factors = {10: 1.0, 20: 2.0, 30: 1.0, 40: 2.0}
    others = [(user, movie, (1 + user % 2) * f) for user in USERS for movie, f in factors.items()]
    train = ratings_table([*others, (3, 10, 2.0), (3, 30, 2.0), (3, 40, 4.0)])
    model = MatrixFactorisationRecommender(1, 0.5, 0.5, n_rounds=50).fit(train)
    assert model.predict(3, 20) == pytest.approx(4, abs=0.3)


def test_huge_penalties_shrink_predictions_to_zero():
    small = MatrixFactorisationRecommender(2, 1e6, 1e6).fit(LINA_AND_BEN)
    assert small.predict(1, 10) == pytest.approx(0, abs=0.01)


def test_the_same_seed_gives_the_same_model():
    first, second = (MatrixFactorisationRecommender(seed=3).fit(LINA_AND_BEN) for _ in range(2))
    assert first.predict(1, 10) == second.predict(1, 10)


def test_recommends_unseen_movies_by_predicted_rating():
    others = [(user, movie, movie / 10) for user in USERS for movie in (10, 20, 30, 40)]
    train = ratings_table([*others, (3, 10, 1.0), (3, 20, 2.0)])
    model = MatrixFactorisationRecommender(1, 0.5, 0.5, n_rounds=50).fit(train)
    assert model.recommend(user_id=3, k=1) == [40]
    assert model.recommend(user_id=3, k=5) == [40, 30]
    assert model.recommend(user_id=USERS[0], k=2) == []
    assert model.recommend(user_id=99, k=2) == []
