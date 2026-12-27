import numpy as np
import pandas as pd
import pytest

from cinesequence.models.sparse_item_knn import SparseItemKNNRecommender
from cinesequence.store import Store
from cinesequence.training import retrain as retraining
from cinesequence.training.retrain import (
    Rules,
    clearly_worse,
    ratings_to_learn,
    retrain,
    train_first_model,
)

RULES = Rules(min_ratings=6, min_visitors=2)


@pytest.fixture
def base():
    """Two groups of users: one likes movies 1 to 12, the other 21 to 32."""
    rng = np.random.default_rng(0)
    rows = [
        (user, movie + 20 * (user % 2), 5.0, time)
        for user in range(30)
        for time, movie in enumerate(rng.permutation(np.arange(1, 13))[:10])
    ]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


@pytest.fixture
def store(tmp_path, base):
    store = Store(f"sqlite:///{tmp_path / 'test.db'}")
    train_first_model(store, base)
    return store


def live(store):
    return SparseItemKNNRecommender.from_bytes(store.artifact(store.live_model().version))


def test_waits_for_enough_ratings_and_visitors(store):
    assert ratings_to_learn(store, RULES) is None
    store.share_ratings("lina", {movie: 5.0 for movie in range(1, 11)})
    assert ratings_to_learn(store, RULES) is None  # Enough ratings, but from one visitor
    store.share_ratings("ben", {1: 5.0})
    assert ratings_to_learn(store, RULES) == (11, 2)


def test_learns_a_movie_that_only_visitors_have_rated(store, base):
    assert live(store).similar_movies(99, 5) == []
    for visitor in range(5):
        store.share_ratings(str(visitor), {1: 5.0, 2: 5.0, 99: 5.0})
    assert retrain(store, base)
    assert set(live(store).similar_movies(99, 5)) == {1, 2}
    assert store.live_model().n_shared_ratings == 15
    assert ratings_to_learn(store, RULES) is None  # They are not new any more


def scores(recall, ndcg):
    return pd.DataFrame({"recall@10": [recall] * 100, "ndcg@10": [ndcg] * 100})


@pytest.mark.parametrize(
    ("new", "goes_live"),
    [
        (scores(0.2, 0.2), True),
        (scores(0.1, 0.1), True),
        (scores(0.2, 0.05), False),  # One worse score is enough
    ],
)
def test_a_worse_model_does_not_go_live(store, base, monkeypatch, new, goes_live):
    for visitor in range(5):
        store.share_ratings(str(visitor), {1: 5.0, 99: 5.0})
    answers = iter([scores(0.1, 0.1), new])
    monkeypatch.setattr(retraining, "score", lambda *_: next(answers))
    first = store.live_model().version
    assert retrain(store, base) == goes_live
    assert (store.live_model().version != first) == goes_live
    assert store.models()[0].recall_at_10 == pytest.approx(new["recall@10"].mean())
    assert ratings_to_learn(store, RULES) is None  # A failed training is not repeated


def test_old_model_is_compared_without_the_new_ratings(store, base, monkeypatch):
    store.share_ratings("lina", {1: 5.0, 2: 4.0})
    retrain(store, base)
    store.share_ratings("ben", {3: 5.0, 4: 4.0})
    trained_on = []

    def remember(train, histories, validation):
        trained_on.append(set(train.loc[train["changed_at"] > 0, "movieId"]))
        assert not train.merge(validation, on=["userId", "movieId"]).size
        return scores(0.1, 0.1)

    monkeypatch.setattr(retraining, "score", remember)
    retrain(store, base)
    old, new = trained_on
    assert old < new
    assert old <= {1, 2}


@pytest.mark.parametrize(
    ("n_better", "n_worse", "change", "expected"),
    [
        (50, 50, 0.01, False),
        (45, 55, 0.01, False),  # Can easily be chance
        (20, 80, 0.01, True),  # Small losses, but for clearly more users
        (80, 20, 0.01, False),
        (0, 5, 1.0, True),  # Few users, but the average drops by 5% or more
    ],
)
def test_clearly_worse(n_better, n_worse, change, expected):
    old = pd.Series([0.5] * 100)
    changes = [change] * n_better + [-change] * n_worse + [0.0] * (100 - n_better - n_worse)
    assert clearly_worse(old, old + pd.Series(changes)) == expected
