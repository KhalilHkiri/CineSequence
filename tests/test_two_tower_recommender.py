import pandas as pd
import pytest

from cinesequence.models.two_tower_recommender import TwoTowerRecommender

CARTOONS, HORROR = [10, 20, 30, 40, 50], [60, 70, 80, 90, 100]
MOVIES = pd.DataFrame({"movieId": CARTOONS + HORROR, "genres": ["Animation"] * 5 + ["Horror"] * 5})


@pytest.fixture(scope="module")
def model():
    """Every user likes four movies of one kind. User 100 hated a cartoon and liked nothing."""
    rows = [
        (user, movie, 5.0, 1)
        for user in range(40)
        for position, movie in enumerate(CARTOONS if user % 2 == 0 else HORROR)
        if position != user // 2 % 5
    ]
    rows.append((100, 10, 0.5, 1))
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    return TwoTowerRecommender(
        length=4, size=16, n_epochs=60, batch_size=8, learning_rate=0.01
    ).fit(train, MOVIES)


def test_recommends_the_missing_movie_of_the_same_kind(model):
    assert model.recommend(0, k=1) == [10]
    assert model.recommend(2, k=1) == [20]
    assert model.recommend(1, k=1) == [60]


def test_never_recommends_rated_movies_or_padding(model):
    assert sorted(model.recommend(0, k=20)) == [10, *HORROR]
    assert sorted(model.recommend(100, k=20)) == [20, 30, 40, 50, *HORROR]


def test_unknown_user_gets_nothing(model):
    assert model.recommend(999, k=10) == []
