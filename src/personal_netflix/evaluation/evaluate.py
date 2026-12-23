"""Compare the models. Run: uv run python -m personal_netflix.evaluation.evaluate"""

from statistics import fmean
from typing import Protocol

import pandas as pd

from personal_netflix.data.download import download
from personal_netflix.data.split import split_by_user_time
from personal_netflix.evaluation.metrics import ndcg_at_k, recall_at_k
from personal_netflix.models.item_knn import ItemKNNRecommender
from personal_netflix.models.popularity import PopularityRecommender

LIKED_RATING = 4.0


class Recommender(Protocol):
    def recommend(self, user_id: int, k: int) -> list[int]: ...


def evaluate(model: Recommender, held_out: pd.DataFrame, k: int = 10) -> dict[str, float]:
    """Average each metric over the users who liked at least one held-out movie."""
    liked = held_out[held_out["rating"] >= LIKED_RATING]
    relevant_by_user = liked.groupby("userId")["movieId"].agg(set)
    if relevant_by_user.empty:
        raise ValueError("No user liked any held-out movie, so there is nothing to score")

    recalls, ndcgs = [], []
    for user_id, relevant in relevant_by_user.items():
        recommended = model.recommend(user_id, k)
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
    return {f"recall@{k}": fmean(recalls), f"ndcg@{k}": fmean(ndcgs), "users": len(recalls)}


def main() -> None:
    split = split_by_user_time(pd.read_csv(download() / "ratings.csv"))
    # Compare models on validation. Test stays untouched until the final comparison.
    for model in (PopularityRecommender(), ItemKNNRecommender()):
        scores = evaluate(model.fit(split.train), split.validation)
        print(type(model).__name__, *(f"{name}={value:.4g}" for name, value in scores.items()))


if __name__ == "__main__":
    main()
