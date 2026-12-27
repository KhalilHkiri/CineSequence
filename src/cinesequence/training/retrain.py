"""Train the model again when visitors have shared enough new ratings. See docs/operations.md."""

import logging
from typing import NamedTuple

import pandas as pd

from cinesequence.data.split import split_by_user_time
from cinesequence.evaluation.evaluate import evaluate
from cinesequence.evaluation.tune_knn import compare_users
from cinesequence.models.sparse_item_knn import SparseItemKNNRecommender
from cinesequence.store import NewRatings, Store

logger = logging.getLogger(__name__)

# A new model must not go live if its average score drops by more than 5%, or if it is worse for
# clearly more users. Smaller drops happen by chance, because we only compare a few hundred users.
MAX_LOSS = 0.05
MAX_P_VALUE = 0.05


class Rules(NamedTuple):
    """When to train again."""

    min_ratings: int = 200
    min_visitors: int = 10  # So that a single busy visitor cannot start it.


def train_first_model(store: Store, base: pd.DataFrame) -> int:
    """Train on MovieLens only, for a new database."""
    logger.info("Training the first model")
    return store.add_model(SparseItemKNNRecommender().fit(base).to_bytes(), data_until=0)


def ratings_to_learn(store: Store, rules: Rules) -> NewRatings | None:
    """Return how many ratings are new since the last training, or None if that is too few."""
    # A rejected model counts too. Otherwise we would repeat the same failed training every time.
    last = max((model.data_until for model in store.models()), default=0)
    new = store.new_ratings(since=last)
    enough = new.ratings >= rules.min_ratings and new.visitors >= rules.min_visitors
    return new if enough else None


def retrain(store: Store, base: pd.DataFrame) -> bool:
    """Train on MovieLens and all shared ratings. Return whether the new model went live."""
    live = store.live_model()
    if live is None:
        raise RuntimeError("There is no live model to compare with")
    shared = store.shared_ratings()
    everything = combine(base, shared)

    train, validation, _ = split_by_user_time(everything)
    known = train[train["changed_at"] <= live.data_until]
    old_scores = score(known, train, validation)
    new_scores = score(train, train, validation)
    good_enough = not any(clearly_worse(old_scores[m], new_scores[m]) for m in new_scores)
    old_means, new_means = old_scores.mean(), new_scores.mean()
    logger.info("Old model: %s", old_means.round(4).to_dict())
    logger.info("New model: %s", new_means.round(4).to_dict())

    # The comparison held ratings back. The live model learns from all of them.
    artifact = SparseItemKNNRecommender().fit(everything).to_bytes() if good_enough else None
    data_until = int(shared["changed_at"].max())
    version = store.add_model(artifact, data_until, len(shared), *map(float, new_means))
    logger.info("Version %d is %s", version, "live" if good_enough else "rejected")
    return good_enough


def clearly_worse(old: pd.Series, new: pd.Series) -> bool:
    """Compare two models by the scores that each user got from them."""
    if new.mean() < old.mean() * (1 - MAX_LOSS):
        return True
    users = compare_users(old, new)
    return users.worse > users.better and users.p_value < MAX_P_VALUE


def combine(base: pd.DataFrame, shared: pd.DataFrame) -> pd.DataFrame:
    """Put the shared ratings below MovieLens, with user ids that MovieLens does not use."""
    visitors = pd.factorize(shared["visitor_id"])[0] + int(base["userId"].max()) + 1
    converted = pd.DataFrame(
        {
            "userId": visitors,
            "movieId": shared["movieId"],
            "rating": shared["rating"],
            "timestamp": shared["changed_at"] // 1_000_000,
            "changed_at": shared["changed_at"],
        }
    )
    base = base[["userId", "movieId", "rating", "timestamp"]].assign(changed_at=0)
    return pd.concat([base, converted], ignore_index=True)


def score(train: pd.DataFrame, histories: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Train on some ratings, recommend to everyone and return the scores of each user."""
    model = _ForHistories(SparseItemKNNRecommender().fit(train), histories)
    return evaluate(model, validation)


class _ForHistories:
    """Recommends like the app: from a visitor's ratings, even if the model never saw them."""

    def __init__(self, model: SparseItemKNNRecommender, histories: pd.DataFrame) -> None:
        self._model = model
        self._histories = {
            user: dict(zip(rows["movieId"], rows["rating"], strict=True))
            for user, rows in histories.groupby("userId")
        }

    def recommend(self, user_id: int, k: int) -> list[int]:
        found = self._model.recommend_for_ratings(self._histories.get(user_id, {}), k)
        return [recommendation.movie_id for recommendation in found]
