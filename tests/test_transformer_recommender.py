import pandas as pd
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from personal_netflix.models.transformer_recommender import TransformerRecommender


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """Everyone rates movies 10, 20, ..., 80 in this order, but starts and stops elsewhere."""
    rows = [
        (user, 10 * movie, movie)
        for user in range(40)
        for movie in range(user % 3 + 1, user % 3 + 7 - user // 20)
    ]
    train = pd.DataFrame(rows, columns=["userId", "movieId", "timestamp"])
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
