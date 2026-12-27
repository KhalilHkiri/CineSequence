import pandas as pd
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from personal_netflix.models.transformer_recommender import TransformerRecommender


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """Everyone rates movies 10, 20, ..., 80 in this order, but starts and stops elsewhere."""
    rows = [
        (user, 10 * movie, 4.0, movie)
        for user in range(40)
        for movie in range(user % 3 + 1, user % 3 + 7 - user // 20)
    ]
    train = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    model = TransformerRecommender(length=5, size=16, n_epochs=40, batch_size=8, learning_rate=0.01)
    log_dir = tmp_path_factory.mktemp("log")
    model.fit(train, log_dir, after_epoch=lambda number: {"validation/epoch": number})
    model.log = EventAccumulator(str(log_dir)).Reload()
    return model


def test_recommends_the_movie_that_comes_next(model):
    assert model.recommend(0, k=1) == [70]  # Rated 10 to 60
    assert model.recommend(21, k=1) == [60]  # Rated 10 to 50


def test_never_recommends_seen_movies_or_padding(model):
    assert sorted(model.recommend(0, k=10)) == [70, 80]


def test_unknown_user_gets_nothing(model):
    assert model.recommend(999, k=10) == []


def test_writes_the_progress_for_tensorboard(model):
    # 40 users with one piece each, 8 per step: 5 steps per epoch and 200 steps in total.
    losses = [entry.value for entry in model.log.Scalars("training/loss")]
    assert len(losses) == 40
    assert losses[-1] < losses[0]
    assert model.log.Scalars("training/epochs done (height)")[-1].value == 40
    assert [entry.step for entry in model.log.Scalars("each epoch/loss")] == list(range(1, 41))
    assert [entry.value for entry in model.log.Scalars("validation/epoch")] == list(range(1, 41))


@pytest.fixture(scope="module")
def loved_or_hated():
    """Everyone rates movie 10 and then 20. Who loved 20 goes on to 30, who hated it to 40."""
    rows = []
    for user in range(40):
        loved = user % 2 == 0
        rows += [(user, 10, 3.0, 1), (user, 20, 5.0 if loved else 0.5, 2)]
        if user >= 2:  # Users 0 and 1 have not rated the third movie yet
            rows.append((user, 30 if loved else 40, 3.0, 3))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def recommendations(train, use_stars):
    model = TransformerRecommender(
        length=4, size=16, n_epochs=40, batch_size=8, learning_rate=0.01, use_stars=use_stars
    ).fit(train)
    return model.recommend(0, k=1), model.recommend(1, k=1)


def test_stars_change_the_recommendation(loved_or_hated):
    assert recommendations(loved_or_hated, use_stars=True) == ([30], [40])


def test_without_stars_both_users_look_the_same(loved_or_hated):
    first, second = recommendations(loved_or_hated, use_stars=False)
    assert first == second
