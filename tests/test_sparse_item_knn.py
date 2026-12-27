import numpy as np
import pandas as pd
import pytest

from cinesequence.models.item_knn import ItemKNNRecommender
from cinesequence.models.sparse_item_knn import SparseItemKNNRecommender


@pytest.fixture
def ratings() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pairs = np.argwhere(rng.random((60, 40)) < 0.3)
    # Ids with gaps, so that an id cannot be mistaken for a row number.
    table = pd.DataFrame({"userId": pairs[:, 0] * 3 + 5, "movieId": pairs[:, 1] * 7 + 2})
    table["rating"] = rng.integers(1, 11, len(table)) / 2
    return table.sample(frac=1, random_state=0)


@pytest.mark.parametrize("n_neighbours", [3, 20, 100])
def test_gives_the_same_neighbours_as_the_simple_version(ratings, n_neighbours):
    simple = ItemKNNRecommender(n_neighbours).fit(ratings)
    # A block size that does not divide 40 also checks the last, shorter block.
    scalable = SparseItemKNNRecommender(n_neighbours, block_size=7).fit(ratings)
    np.testing.assert_allclose(scalable._neighbours.toarray(), simple._neighbours, atol=1e-6)


def test_gives_the_same_recommendations_as_the_simple_version(ratings):
    simple = ItemKNNRecommender(5).fit(ratings)
    scalable = SparseItemKNNRecommender(5, block_size=7).fit(ratings)
    for user_id in ratings["userId"].unique():
        assert scalable.recommend(user_id, 10) == simple.recommend(user_id, 10)


def test_recommends_nothing_to_unknown_users(ratings):
    model = SparseItemKNNRecommender().fit(ratings)
    assert [model.recommend(user_id, 3) for user_id in (0, 6, 10_000)] == [[], [], []]


def test_recommends_to_new_visitors_like_the_simple_version(ratings):
    simple = ItemKNNRecommender(5).fit(ratings)
    scalable = SparseItemKNNRecommender(5, block_size=7).fit(ratings)
    restored = SparseItemKNNRecommender.from_bytes(scalable.to_bytes())
    for visitor in ({2: 5.0, 9: 4.0, 16: 1.0, 9999: 5.0}, {2: 1.0}, {9999: 5.0}, {}):
        expected = simple.recommend_for_ratings(visitor, 10)
        assert scalable.recommend_for_ratings(visitor, 10) == expected
        assert restored.recommend_for_ratings(visitor, 10) == expected
    for movie_id in (2, 9, 9999):
        assert restored.similar_movies(movie_id, 5) == simple.similar_movies(movie_id, 5)
