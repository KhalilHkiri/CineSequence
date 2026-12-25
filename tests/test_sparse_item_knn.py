import numpy as np
import pandas as pd
import pytest

from personal_netflix.models.item_knn import ItemKNNRecommender
from personal_netflix.models.sparse_item_knn import SparseItemKNNRecommender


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
