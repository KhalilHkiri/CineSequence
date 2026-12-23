import numpy as np
import pandas as pd
import pytest

from personal_netflix.models.item_knn import (
    ItemKNNRecommender,
    cosine_similarity,
    keep_top_neighbours,
    shrink,
)


def test_cosine_worked_example():
    # Columns a = (3, 4) and b = (4, 3): dot product 24, both of length 5.
    similarity = cosine_similarity(np.array([[3.0, 4.0], [4.0, 3.0]]))
    np.testing.assert_allclose(similarity, [[1, 24 / 25], [24 / 25, 1]])


def test_cosine_compares_movies_not_users():
    assert cosine_similarity(np.ones((2, 3))).shape == (3, 3)


def test_cosine_ignores_scale_and_is_zero_without_shared_users():
    similarity = cosine_similarity(np.array([[1.0, 5.0, 0.0], [0.0, 0.0, 2.0]]))
    np.testing.assert_allclose(similarity, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])


def test_cosine_handles_a_movie_without_ratings():
    similarity = cosine_similarity(np.array([[1.0, 0.0], [2.0, 0.0]]))
    np.testing.assert_allclose(similarity, [[1, 0], [0, 0]], atol=1e-12)


def test_shrink_trusts_pairs_with_many_shared_users_more():
    similarity = np.array([[1.0, 1.0, 0.5]])
    shared_users = np.array([[1.0, 90.0, 0.0]])
    np.testing.assert_allclose(shrink(similarity, shared_users, 10), [[1 / 11, 0.9, 0]])


def test_keep_top_neighbours_works_per_row_and_leaves_the_input_unchanged():
    similarity = np.array([[0.0, 0.9, 0.2, 0.5], [0.1, 0.0, 0.3, 0.2]])
    original = similarity.copy()
    result = keep_top_neighbours(similarity, 2)
    np.testing.assert_allclose(result, [[0, 0.9, 0, 0.5], [0, 0, 0.3, 0.2]])
    np.testing.assert_array_equal(similarity, original)


@pytest.mark.parametrize("n_neighbours", [2, 5])
def test_keep_top_neighbours_with_too_few_movies_keeps_all(n_neighbours):
    similarity = np.array([[0.0, 0.4], [0.4, 0.0]])
    np.testing.assert_allclose(keep_top_neighbours(similarity, n_neighbours), similarity)


def test_recommends_what_similar_users_liked_and_skips_seen_movies():
    # Users 1 and 2 like movies 10, 20 and 30. Users 3 and 4 like movies 40 and 50.
    likes = {1: [10, 20, 30], 2: [10, 20, 30], 3: [40, 50], 4: [40, 50], 5: [10, 20]}
    rows = [(user, movie, 5.0) for user, movies in likes.items() for movie in movies]
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating"])
    model = ItemKNNRecommender().fit(train)
    assert model.recommend(user_id=5, k=3) == [30]
    assert model.recommend(user_id=99, k=3) == []
